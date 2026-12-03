"""CLI tool to export trained CTLearn models to ONNX and optional TensorRT engines."""

from __future__ import annotations

import pathlib
from typing import ClassVar

from ctapipe.core import Provenance, Tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import (
    Bool,
    CaselessStrEnum,
    ComponentName,
    Float,
    Int,
    List,
    Path,
    UseEnum,
    classes_with_traits,
    flag,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.instrument.optics import FocalLengthKind
from dl1_data_handler.core.mapper.image import ImageMapper

from ctlearn import __version__ as ctlearn_version
from ctlearn.inference.engines import build_trt_engine_from_onnx
from ctlearn.inference.export import (
    export_keras_to_onnx,
    export_multi_task_to_onnx,
    export_pytorch_to_onnx,
    read_onnx_metadata,
)
from ctlearn.tools.utils import (
    FrameworkType,
    get_lst1_subarray_description,
    setup_framework,
)

__all__ = ["ExportCTLearnModel"]


class ExportCTLearnModel(Tool):
    """Export single-task or multi-task CTLearn models to ONNX and optional TensorRT."""

    name = "ctlearn-export-model"
    description = __doc__

    examples = """
    Export a single PyTorch checkpoint with compact embedded sparse-gather mapper:
    > ctlearn-export-model \\
        --model ctlearn_model.pth \\
        --output ctlearn_model.onnx \\
        --embed-mapper \\
        --mapper-mode auto \\
        --overwrite

    Export three PyTorch checkpoints into a unified multi-task ONNX model:
    > ctlearn-export-model \\
        --type_model type/ctlearn_model.pth \\
        --energy_model energy/ctlearn_model.pth \\
        --cameradirection_model dir/ctlearn_model.pth \\
        --output combined_lst1.onnx \\
        --embed-mapper \\
        --mapper-mode gather \\
        --include-features \\
        --overwrite
    """

    model_path = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
        help="Path to a single trained CTLearn model (.pth/.pt or .keras/.h5).",
    ).tag(config=True)

    load_type_model_from = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
        help="Path to a trained particle-type classification model for multi-task export.",
    ).tag(config=True)

    load_energy_model_from = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
        help="Path to a trained energy regression model for multi-task export.",
    ).tag(config=True)

    load_cameradirection_model_from = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
        help="Path to a trained camera-direction model for multi-task export.",
    ).tag(config=True)

    load_skydirection_model_from = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
        help="Path to a trained sky-direction model for multi-task export.",
    ).tag(config=True)

    output_path = Path(
        default_value="./ctlearn_model.onnx",
        allow_none=False,
        directory_ok=False,
        file_ok=True,
        help="Destination path for the exported .onnx (or .engine/.trt) model.",
    ).tag(config=True)

    embed_mapper = Bool(
        default_value=False,
        allow_none=False,
        help="Embed ImageMapperModule inside the ONNX graph to accept raw (B, C, P) inputs.",
    ).tag(config=True)

    image_mapper_type = ComponentName(
        ImageMapper,
        default_value="BilinearMapper",
        help="ImageMapper class used when embedding the mapper or inferring image shape.",
    ).tag(config=True)

    mapper_mode = CaselessStrEnum(
        ["auto", "gather", "dense", "compressed_dense"],
        default_value="auto",
        allow_none=False,
        help=(
            "In-graph ImageMapperModule mode ('auto' picks compact exact 'gather' for "
            "CPU/portable exports and 'dense'/'compressed_dense' for GPU targets)."
        ),
    ).tag(config=True)

    target_device = CaselessStrEnum(
        ["auto", "cpu", "cuda", "gpu", "tensorrt", "trt"],
        default_value="auto",
        allow_none=False,
        help="Target execution hint used when --mapper-mode=auto.",
    ).tag(config=True)

    subarray_file = Path(
        default_value=None,
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
        help="Optional HDF5 file containing SubarrayDescription (defaults to bundled LST-1).",
    ).tag(config=True)

    tel_id = Int(
        default_value=1,
        allow_none=False,
        min=1,
        help="Telescope ID in SubarrayDescription whose camera geometry is mapped.",
    ).tag(config=True)

    focal_length_choice = UseEnum(
        FocalLengthKind,
        default_value=FocalLengthKind.EFFECTIVE,
        help="Focal length choice when loading SubarrayDescription.",
    ).tag(config=True)

    input_shape = List(
        trait=Int(),
        default_value=None,
        allow_none=True,
        help="Optional explicit PyTorch input shape [C, H, W] (or [C, P] with --embed-mapper).",
    ).tag(config=True)

    include_features = Bool(
        default_value=False,
        allow_none=False,
        help="Include backbone feature vector outputs in the exported ONNX graph.",
    ).tag(config=True)

    fp16 = Bool(
        default_value=False,
        allow_none=False,
        help="Convert eligible ONNX weights to FP16 and enable FP16 for TensorRT builds.",
    ).tag(config=True)

    opset_version = Int(
        default_value=17,
        allow_none=False,
        min=11,
        help="ONNX opset version for export.",
    ).tag(config=True)

    validate = Bool(
        default_value=True,
        allow_none=False,
        help="Validate exported ONNX model outputs against the source model using ONNX Runtime.",
    ).tag(config=True)

    rtol = Float(
        default_value=None,
        allow_none=True,
        min=0.0,
        help="Optional relative tolerance override for numerical parity validation.",
    ).tag(config=True)

    atol = Float(
        default_value=None,
        allow_none=True,
        min=0.0,
        help="Optional absolute tolerance override for numerical parity validation.",
    ).tag(config=True)

    build_trt_engine = Bool(
        default_value=False,
        allow_none=False,
        help="Also compile and cache a TensorRT .engine plan from the exported ONNX file.",
    ).tag(config=True)

    trt_min_batch = Int(
        default_value=1,
        allow_none=False,
        min=1,
        help="Minimum batch size for TensorRT dynamic optimization profile.",
    ).tag(config=True)

    trt_opt_batch = Int(
        default_value=256,
        allow_none=False,
        min=1,
        help="Optimal batch size for TensorRT dynamic optimization profile.",
    ).tag(config=True)

    trt_max_batch = Int(
        default_value=1024,
        allow_none=False,
        min=1,
        help="Maximum batch size for TensorRT dynamic optimization profile.",
    ).tag(config=True)

    trt_workspace_mb = Int(
        default_value=2048,
        allow_none=False,
        min=1,
        help="TensorRT builder workspace limit in MiB.",
    ).tag(config=True)

    trt_cache_dir = Path(
        default_value=None,
        allow_none=True,
        help="Optional cache directory for compiled TensorRT engines.",
    ).tag(config=True)

    aliases: ClassVar[dict] = {
        ("m", "model"): "ExportCTLearnModel.model_path",
        ("t", "type_model"): "ExportCTLearnModel.load_type_model_from",
        ("e", "energy_model"): "ExportCTLearnModel.load_energy_model_from",
        (
            "d",
            "cameradirection_model",
        ): "ExportCTLearnModel.load_cameradirection_model_from",
        ("s", "skydirection_model"): "ExportCTLearnModel.load_skydirection_model_from",
        ("o", "output"): "ExportCTLearnModel.output_path",
        "mapper-mode": "ExportCTLearnModel.mapper_mode",
        "mapper_mode": "ExportCTLearnModel.mapper_mode",
        "target-device": "ExportCTLearnModel.target_device",
        "target_device": "ExportCTLearnModel.target_device",
        "image_mapper_type": "ExportCTLearnModel.image_mapper_type",
        "subarray-file": "ExportCTLearnModel.subarray_file",
        "subarray_file": "ExportCTLearnModel.subarray_file",
        "tel-id": "ExportCTLearnModel.tel_id",
        "tel_id": "ExportCTLearnModel.tel_id",
        "focal-length-choice": "ExportCTLearnModel.focal_length_choice",
        "focal_length_choice": "ExportCTLearnModel.focal_length_choice",
        "input-shape": "ExportCTLearnModel.input_shape",
        "input_shape": "ExportCTLearnModel.input_shape",
        "opset-version": "ExportCTLearnModel.opset_version",
        "opset_version": "ExportCTLearnModel.opset_version",
        "rtol": "ExportCTLearnModel.rtol",
        "atol": "ExportCTLearnModel.atol",
        "trt-cache-dir": "ExportCTLearnModel.trt_cache_dir",
        "trt-min-batch": "ExportCTLearnModel.trt_min_batch",
        "trt-opt-batch": "ExportCTLearnModel.trt_opt_batch",
        "trt-max-batch": "ExportCTLearnModel.trt_max_batch",
        "trt-workspace-mb": "ExportCTLearnModel.trt_workspace_mb",
    }

    flags: ClassVar[dict] = {
        **flag(
            "embed-mapper",
            "ExportCTLearnModel.embed_mapper",
            "Embed ImageMapperModule inside the ONNX graph",
            "Do not embed ImageMapperModule inside the ONNX graph",
        ),
        **flag(
            "include-features",
            "ExportCTLearnModel.include_features",
            "Export backbone feature vector outputs",
            "Export only task prediction outputs",
        ),
        **flag(
            "fp16",
            "ExportCTLearnModel.fp16",
            "Convert eligible ONNX weights to FP16",
            "Keep FP32 ONNX weights",
        ),
        **flag(
            "build-trt-engine",
            "ExportCTLearnModel.build_trt_engine",
            "Compile TensorRT engine from exported ONNX",
            "Do not compile TensorRT engine",
        ),
        **flag(
            "validate",
            "ExportCTLearnModel.validate",
            "Validate ONNX outputs against source framework",
            "Skip ONNX Runtime parity validation",
        ),
        **flag(
            "overwrite",
            "Tool.overwrite",
            "Overwrite existing output file",
            "Do not overwrite existing output file",
        ),
    }

    classes = classes_with_traits(ImageMapper)

    def _resolve_output_targets(self) -> tuple[pathlib.Path, bool, pathlib.Path]:
        """Resolve output path, TensorRT flag, and ONNX target path."""
        out_path = pathlib.Path(self.output_path)
        wants_trt_output = out_path.suffix.lower() in {".engine", ".trt"}
        onnx_target = out_path.with_suffix(".onnx") if wants_trt_output else out_path
        return out_path, wants_trt_output, onnx_target

    def setup(self):
        """Validate model selections and prepare optional ImageMapper."""
        self.log.info("ctlearn version %s", ctlearn_version)

        out_path, wants_trt_output, onnx_target = self._resolve_output_targets()
        if out_path.exists() and not self.overwrite:
            raise ToolConfigurationError(
                f"Output file '{out_path}' already exists. Pass --overwrite to replace it."
            )
        if wants_trt_output and onnx_target.exists() and not self.overwrite:
            raise ToolConfigurationError(
                f"Intermediate ONNX file '{onnx_target}' already exists. "
                "Pass --overwrite to replace it."
            )

        self.task_models = {
            task: path
            for task, path in (
                ("type", self.load_type_model_from),
                ("energy", self.load_energy_model_from),
                ("cameradirection", self.load_cameradirection_model_from),
                ("skydirection", self.load_skydirection_model_from),
            )
            if path is not None
        }

        if self.model_path is not None and self.task_models:
            raise ToolConfigurationError(
                "Specify either --model for single-model export OR task-specific flags "
                "(--type_model / --energy_model / --cameradirection_model / --skydirection_model), "
                "not both."
            )
        if self.model_path is None and not self.task_models:
            raise ToolConfigurationError(
                "No input model specified. Provide --model or at least one task model path."
            )

        model_paths = (
            [self.model_path]
            if self.model_path is not None
            else list(self.task_models.values())
        )
        self.framework_type, _, _, _ = setup_framework(model_paths)
        if self.framework_type not in (FrameworkType.PYTORCH, FrameworkType.KERAS):
            raise ToolConfigurationError(
                f"ExportCTLearnModel expects PyTorch (.pt/.pth) or Keras (.keras/.h5) "
                f"models, got '{self.framework_type.value}'."
            )
        if self.framework_type == FrameworkType.KERAS and self.task_models:
            raise ToolConfigurationError(
                "Multi-task combined export is supported for PyTorch checkpoints; "
                "for Keras models, pass a single --model path."
            )

        for path in model_paths:
            Provenance().add_input_file(path, role="Model", add_meta=False)

        self.image_mapper = None
        if (
            self.embed_mapper
            or self.subarray_file is not None
            or (
                self.framework_type == FrameworkType.PYTORCH
                and self.input_shape is None
            )
        ):
            if self.subarray_file is not None:
                subarray = SubarrayDescription.from_hdf(
                    self.subarray_file,
                    focal_length_choice=self.focal_length_choice,
                )
                Provenance().add_input_file(
                    self.subarray_file,
                    role="SubarrayDescription",
                    add_meta=False,
                )
            else:
                subarray = get_lst1_subarray_description(
                    focal_length_choice=self.focal_length_choice
                )
            if self.tel_id not in subarray.tel:
                raise ToolConfigurationError(
                    f"Telescope ID {self.tel_id} not found in subarray {sorted(subarray.tel)}."
                )
            self.image_mapper = ImageMapper.from_name(
                name=self.image_mapper_type,
                geometry=subarray.tel[self.tel_id].camera.geometry,
                subarray=subarray,
                parent=self,
            )

        self.parsed_input_shape = (
            tuple(self.input_shape) if self.input_shape is not None else None
        )

    def start(self):
        """Run ONNX export (and optional TensorRT compilation) and log summary details."""
        out_path, wants_trt_output, onnx_target = self._resolve_output_targets()

        if self.model_path is not None:
            if self.framework_type == FrameworkType.KERAS:
                exported = export_keras_to_onnx(
                    self.model_path,
                    onnx_target,
                    image_mapper=self.image_mapper,
                    embed_mapper=self.embed_mapper,
                    include_features=self.include_features,
                    fp16=self.fp16,
                    opset_version=self.opset_version,
                    validate=self.validate,
                    rtol=self.rtol,
                    atol=self.atol,
                )
            else:
                exported = export_pytorch_to_onnx(
                    self.model_path,
                    onnx_target,
                    input_shape=self.parsed_input_shape,
                    image_mapper=self.image_mapper,
                    embed_mapper=self.embed_mapper,
                    mapper_mode=self.mapper_mode,
                    target_device=self.target_device,
                    include_features=self.include_features,
                    fp16=self.fp16,
                    opset_version=self.opset_version,
                    validate=self.validate,
                    rtol=self.rtol,
                    atol=self.atol,
                )
        else:
            exported = export_multi_task_to_onnx(
                self.task_models,
                onnx_target,
                input_shape=self.parsed_input_shape,
                image_mapper=self.image_mapper,
                embed_mapper=self.embed_mapper,
                mapper_mode=self.mapper_mode,
                target_device=self.target_device,
                include_features=self.include_features,
                fp16=self.fp16,
                opset_version=self.opset_version,
                validate=self.validate,
                rtol=self.rtol,
                atol=self.atol,
            )

        Provenance().add_output_file(exported, role="Model", add_meta=False)

        size_mb = exported.stat().st_size / (1024 * 1024)
        meta = read_onnx_metadata(exported)
        self.log.info(
            "Exported ONNX model to '%s' (%.2f MB, tasks=%s, embedded_mapper=%s, "
            "mapper_mode=%s, precision=%s, outputs=%s)",
            exported,
            size_mb,
            meta.get("task_names"),
            meta.get("embedded_mapper"),
            meta.get("mapper_mode"),
            meta.get("precision"),
            meta.get("output_names"),
        )

        if self.build_trt_engine or wants_trt_output:
            engine_dest = out_path if wants_trt_output else None
            engine_path = build_trt_engine_from_onnx(
                exported,
                engine_path=engine_dest,
                precision="fp16" if self.fp16 else "fp32",
                min_batch=self.trt_min_batch,
                opt_batch=self.trt_opt_batch,
                max_batch_size=self.trt_max_batch,
                workspace_size_mb=self.trt_workspace_mb,
                cache_dir=self.trt_cache_dir,
                force_rebuild=self.overwrite,
            )
            Provenance().add_output_file(engine_path, role="Model", add_meta=False)
            self.log.info("Built TensorRT engine at '%s'", engine_path)

    def finish(self):
        """Finalize tool execution."""
        self.log.info("Export tool finished.")


def main():
    """Main entry point for ``ctlearn-export-model``."""
    tool = ExportCTLearnModel()
    tool.run()


if __name__ == "__main__":
    main()
