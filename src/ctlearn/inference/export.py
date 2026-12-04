"""ONNX export, FP16 weight compression, and metadata embedding utilities for CTLearn."""

from __future__ import annotations

import copy
import inspect
import io
import json
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    import onnx

from ctlearn import __version__ as ctlearn_version
from ctlearn.inference.mapper_layer import (
    ImageMapperModule,
    MappedCTLearnWrapper,
    MultiTaskCTLearnWrapper,
    infer_pytorch_task_names,
)
from ctlearn.tools.utils import (
    get_lst1_subarray_description,
    model_conv_backend,
    validate_conv_backend,
)

__all__ = [
    "convert_onnx_to_fp16",
    "embed_onnx_metadata",
    "export_keras_to_onnx",
    "export_multi_task_to_onnx",
    "export_pytorch_to_onnx",
    "read_onnx_metadata",
]

_DEFAULT_FP32_RTOL = 1e-3
_DEFAULT_FP32_ATOL = 1e-4
_DEFAULT_FP16_RTOL = 5e-2
_DEFAULT_FP16_ATOL = 1e-2


def _import_onnx():
    """Lazily import optional ``onnx`` package with an actionable error."""
    try:
        import onnx
    except ImportError as err:
        raise ImportError(
            "Optional dependency 'onnx' is required for ONNX export and metadata "
            "inspection. Install it with: pip install 'ctlearn[onnx]'."
        ) from err
    return onnx


def _to_json_compatible(value: Any) -> Any:
    """Recursively convert sets, Paths, Enums, and NumPy values to JSON-safe objects."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_to_json_compatible(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "value"):
        return _to_json_compatible(value.value)
    return str(value)


def _encode_metadata_value(value: Any) -> str:
    """Encode a metadata value as a string or JSON string for ONNX metadata_props."""
    if isinstance(value, str):
        return value
    return json.dumps(_to_json_compatible(value))


def _decode_metadata_value(raw: str) -> Any:
    """Decode an ONNX metadata property string, parsing JSON values when applicable."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def embed_onnx_metadata(
    onnx_model: onnx.ModelProto,
    metadata: Mapping[str, Any],
) -> onnx.ModelProto:
    """Write CTLearn metadata properties into ``onnx.ModelProto.metadata_props``.

    Parameters
    ----------
    onnx_model : onnx.ModelProto
        Loaded ONNX protobuf model to annotate in-place.
    metadata : mapping of str to Any
        Key/value metadata dictionary. Non-string values are JSON-serialized.

    Returns
    -------
    onnx.ModelProto
        The annotated ONNX model.
    """
    existing = {prop.key: prop for prop in onnx_model.metadata_props}
    for key, value in metadata.items():
        encoded = _encode_metadata_value(value)
        if key in existing:
            existing[key].value = encoded
        else:
            prop = onnx_model.metadata_props.add()
            prop.key = str(key)
            prop.value = encoded
    return onnx_model


def _shape_from_value_info(value_info: onnx.ValueInfoProto) -> list[int | str | None]:
    """Extract tensor dimensions from an ONNX ValueInfoProto."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append(None)
    return dims


def read_onnx_metadata(model_or_path: str | Path | onnx.ModelProto) -> dict[str, Any]:
    """Read CTLearn metadata properties and graph IO descriptors from an ONNX model.

    Parameters
    ----------
    model_or_path : str, pathlib.Path, or onnx.ModelProto
        Path to an ``.onnx`` file or an already-loaded ``onnx.ModelProto``.

    Returns
    -------
    dict
        Normalized metadata dictionary containing ``task_names``,
        ``embedded_mapper``, ``mapper_mode``, ``n_pixels``, ``image_shape``,
        ``n_channels``, ``include_features``, ``conv_backend``, ``precision``,
        ``output_names``, ``prediction_output_names``, ``feature_output_names``,
        ``input_name``, ``input_shape``, ``channels_first``, and
        ``type_output_is_logits``.
    """
    onnx = _import_onnx()
    if isinstance(model_or_path, onnx.ModelProto):
        model = model_or_path
    else:
        model = onnx.load(str(model_or_path), load_external_data=False)

    meta: dict[str, Any] = {
        prop.key: _decode_metadata_value(prop.value) for prop in model.metadata_props
    }

    graph_inputs = list(model.graph.input)
    graph_outputs = list(model.graph.output)

    if graph_inputs:
        input_info = graph_inputs[0]
        meta.setdefault("input_name", input_info.name)
        meta.setdefault("input_shape", _shape_from_value_info(input_info))
    else:
        meta.setdefault("input_name", "input")
        meta.setdefault("input_shape", [])

    output_names = [out.name for out in graph_outputs]
    meta.setdefault("output_names", output_names)
    meta.setdefault("embedded_mapper", False)
    meta.setdefault("mapper_mode", "none")
    meta.setdefault("include_features", False)
    meta.setdefault("conv_backend", "square")
    meta.setdefault("precision", "fp32")
    meta.setdefault("ctlearn_version", None)
    meta.setdefault("mapper_type", None)
    meta.setdefault("source_framework", "pytorch")
    meta.setdefault("type_output_is_logits", meta["source_framework"] == "pytorch")
    meta.setdefault("channels_first", True)

    if "task_names" not in meta:
        meta["task_names"] = list(meta["output_names"])
    if "prediction_output_names" not in meta:
        task_names = meta["task_names"]
        meta["prediction_output_names"] = {
            task: name for task, name in zip(task_names, meta["output_names"])
        }
    if "feature_output_names" not in meta:
        meta["feature_output_names"] = {}

    input_dims = meta["input_shape"]
    if meta["embedded_mapper"]:
        if meta.get("n_channels") is None and len(input_dims) >= 3:
            c_idx = 1 if meta["channels_first"] else 2
            if isinstance(input_dims[c_idx], int):
                meta["n_channels"] = input_dims[c_idx]
        if meta.get("n_pixels") is None and len(input_dims) >= 3:
            p_idx = 2 if meta["channels_first"] else 1
            if isinstance(input_dims[p_idx], int):
                meta["n_pixels"] = input_dims[p_idx]
    else:
        meta.setdefault("n_pixels", None)
        if len(input_dims) == 4:
            if meta["channels_first"]:
                _, c_dim, h_dim, w_dim = input_dims
            else:
                _, h_dim, w_dim, c_dim = input_dims
            if meta.get("n_channels") is None and isinstance(c_dim, int):
                meta["n_channels"] = c_dim
            if (
                meta.get("image_shape") is None
                and isinstance(h_dim, int)
                and isinstance(w_dim, int)
            ):
                meta["image_shape"] = [h_dim, w_dim]

    if isinstance(meta.get("image_shape"), int):
        side = meta["image_shape"]
        meta["image_shape"] = [side, side]

    meta["embedded_mapper"] = bool(meta["embedded_mapper"])
    meta["include_features"] = bool(meta["include_features"])
    meta["type_output_is_logits"] = bool(meta["type_output_is_logits"])
    meta["channels_first"] = bool(meta["channels_first"])
    return meta


def convert_onnx_to_fp16(
    onnx_model_or_path: str | Path | onnx.ModelProto,
    output_path: str | Path | None = None,
    *,
    min_elements: int = 16,
    skip_op_types: Sequence[str] = (
        "BatchNormalization",
        "Resize",
        "Reshape",
        "Slice",
        "TopK",
        "NonMaxSuppression",
    ),
) -> onnx.ModelProto:
    """Convert large FP32 ONNX weight initializers/constants to FP16 with Cast nodes.

    Keeps graph I/O and compute precision in FP32 while halving weight storage
    footprint in the ``.onnx`` artifact.

    Parameters
    ----------
    onnx_model_or_path : str, pathlib.Path, or onnx.ModelProto
        Input ONNX model or file path.
    output_path : str, pathlib.Path, or None, optional
        If provided, saves the converted model to this path and validates it.
    min_elements : int, default=16
        Minimum tensor element count eligible for FP16 conversion.
    skip_op_types : sequence of str
        Operator types whose inputs stay in FP32 to avoid shape or precision issues.

    Returns
    -------
    onnx.ModelProto
        Converted ONNX model protobuf.
    """
    onnx = _import_onnx()
    from onnx import TensorProto, helper, numpy_helper

    if isinstance(onnx_model_or_path, onnx.ModelProto):
        model = onnx_model_or_path
    else:
        model = onnx.load(str(onnx_model_or_path))

    graph = model.graph
    skip_set = set(skip_op_types)
    fp16_max = float(np.finfo(np.float16).max)

    consumers: dict[str, set[str]] = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, set()).add(node.op_type)

    cast_nodes: list[onnx.NodeProto] = []
    cast_map: dict[str, str] = {}

    def _can_convert(arr: np.ndarray, tensor_name: str) -> bool:
        if arr.size < min_elements or arr.dtype != np.float32:
            return False
        if not np.all(np.isfinite(arr)):
            return False
        if arr.size > 0 and float(np.max(np.abs(arr))) > fp16_max:
            return False
        ops = consumers.get(tensor_name, set())
        return not (ops & skip_set)

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if not _can_convert(arr, init.name):
            continue
        fp16_init = numpy_helper.from_array(arr.astype(np.float16), name=init.name)
        init.CopyFrom(fp16_init)
        cast_out = f"{init.name}__fp32"
        cast_map[init.name] = cast_out
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[init.name],
                outputs=[cast_out],
                to=TensorProto.FLOAT,
            )
        )

    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    out_name = node.output[0]
                    arr = numpy_helper.to_array(attr.t)
                    if _can_convert(arr, out_name):
                        attr.t.CopyFrom(
                            numpy_helper.from_array(
                                arr.astype(np.float16), name=attr.t.name
                            )
                        )
                        cast_out = f"{out_name}__fp32"
                        cast_map[out_name] = cast_out
                        cast_nodes.append(
                            helper.make_node(
                                "Cast",
                                inputs=[out_name],
                                outputs=[cast_out],
                                to=TensorProto.FLOAT,
                            )
                        )

    if cast_map:
        for node in graph.node:
            if node.op_type == "Constant":
                continue
            for idx, inp_name in enumerate(node.input):
                if inp_name in cast_map:
                    node.input[idx] = cast_map[inp_name]

        const_cast_outputs = {
            node.output[0]
            for node in graph.node
            if node.op_type == "Constant" and node.output[0] in cast_map
        }
        init_casts = [c for c in cast_nodes if c.input[0] not in const_cast_outputs]
        const_casts_by_src = {
            c.input[0]: c for c in cast_nodes if c.input[0] in const_cast_outputs
        }
        reordered_nodes = list(init_casts)
        for node in graph.node:
            reordered_nodes.append(node)
            if node.op_type == "Constant" and node.output[0] in const_casts_by_src:
                reordered_nodes.append(const_casts_by_src[node.output[0]])

        del graph.node[:]
        graph.node.extend(reordered_nodes)

    embed_onnx_metadata(model, {"precision": "fp16"})

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(out_path))
        onnx.checker.check_model(str(out_path))
    else:
        onnx.checker.check_model(model)
    return model


def _load_pytorch_checkpoint(
    model_or_path: str | Path | nn.Module | Mapping[str, Any],
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a PyTorch CTLearn model or checkpoint dictionary onto CPU in eval mode."""
    if isinstance(model_or_path, nn.Module):
        module = model_or_path
        ctlearn_config: dict[str, Any] = {}
    elif isinstance(model_or_path, Mapping):
        if "model" not in model_or_path:
            raise TypeError(
                f"Expected a CTLearn checkpoint dictionary with key 'model', "
                f"got dict keys {list(model_or_path.keys())}."
            )
        ctlearn_config = dict(model_or_path.get("ctlearn_config") or {})
        module = model_or_path["model"]
    else:
        ckpt = (
            torch.load(  # NOSONAR: CTLearn checkpoints serialize full nn.Module objects
                str(model_or_path), map_location="cpu", weights_only=False
            )
        )
        if isinstance(ckpt, dict):
            if "model" not in ckpt:
                raise TypeError(
                    f"Expected a CTLearn checkpoint dictionary with key 'model' or an "
                    f"nn.Module at '{model_or_path}', got dict keys {list(ckpt.keys())}. "
                    "Ensure you pass 'ctlearn_model.pth' rather than a state_dict-only file."
                )
            ctlearn_config = ckpt.get("ctlearn_config") or {}
            module = ckpt["model"]
        else:
            ctlearn_config = {}
            module = ckpt

    if isinstance(module, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        module = module.module

    if not isinstance(module, nn.Module):
        raise TypeError(
            f"Expected a PyTorch 'nn.Module' at '{model_or_path}', "
            f"got '{type(module).__name__}'."
        )

    module = module.to("cpu")
    module.eval()
    return module, dict(ctlearn_config)


def _infer_pytorch_channels(
    model: nn.Module,
    ctlearn_config: Mapping[str, Any] | None = None,
) -> int | None:
    """Infer expected input channel count from model layers or saved config."""
    search_root = getattr(model, "backbone", model)
    for submodule in search_root.modules():
        if hasattr(submodule, "in_channels") and isinstance(submodule.in_channels, int):
            return int(submodule.in_channels)
        if isinstance(submodule, nn.BatchNorm2d):
            return int(submodule.num_features)

    if isinstance(ctlearn_config, Mapping):
        for reader_key in ("DLImageReader", "DLWaveformReader", "DLDataReader"):
            reader_cfg = ctlearn_config.get(reader_key)
            if isinstance(reader_cfg, Mapping):
                channels = reader_cfg.get("channels")
                if channels:
                    return len(channels)
                seq_len = reader_cfg.get("sequence_length")
                if isinstance(seq_len, int):
                    return seq_len
    return None


def _infer_spatial_shape_from_config(
    ctlearn_config: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    """Extract spatial image shape from checkpoint config if recorded."""
    if not isinstance(ctlearn_config, Mapping):
        return None
    for section_cfg in ctlearn_config.values():
        if not isinstance(section_cfg, Mapping):
            continue
        for key in ("interpolation_image_shape", "image_shape"):
            val = section_cfg.get(key)
            if isinstance(val, int) and val > 0:
                return (val, val)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                return (int(val[0]), int(val[1]))
    return None


def _normalize_mapper_shape(image_shape: int | Sequence[int]) -> tuple[int, int]:
    """Convert scalar int or 2-element sequence to ``(height, width)``."""
    if isinstance(image_shape, (int, np.integer)):
        side = int(image_shape)
        return (side, side)
    if len(image_shape) == 2:
        return (int(image_shape[0]), int(image_shape[1]))
    raise ValueError(f"Expected int or 2-tuple image_shape, got {image_shape!r}.")


def _build_default_mapper_for_export(
    *,
    image_mapper_type: str,
    geometry: Any,
    subarray: Any,
    n_channels: int | None,
    mapper_mode: str,
    target_device: str,
    conv_backend: str,
) -> ImageMapperModule:
    """Construct an ``ImageMapperModule`` from geometry/subarray (defaulting to LST-1)."""
    if geometry is None:
        if subarray is None:
            subarray = get_lst1_subarray_description()
        first_tel_id = next(iter(subarray.tel))
        geometry = subarray.tel[first_tel_id].camera.geometry

    if image_mapper_type == "HexagdlyMapper" and conv_backend != "hexagdly":
        raise ValueError(
            "Mismatch between image_mapper_type='HexagdlyMapper' and model "
            f"conv_backend={conv_backend!r}."
        )
    if image_mapper_type != "HexagdlyMapper" and conv_backend == "hexagdly":
        raise ValueError(
            f"Mismatch between image_mapper_type={image_mapper_type!r} and model "
            "conv_backend='hexagdly'."
        )

    return ImageMapperModule.from_camera_geometry(
        geometry=copy.deepcopy(geometry),
        mapper_type=image_mapper_type,
        subarray=subarray,
        n_channels=n_channels,
        channels_first=True,
        mode=mapper_mode,
        target_device=target_device,
    )


def _prepare_mapper_and_shapes(
    *,
    models: list[nn.Module],
    ctlearn_configs: list[dict[str, Any]],
    conv_backend: str,
    input_shape: tuple[int, ...] | None,
    image_mapper: Any,
    embed_mapper: bool,
    mapper_mode: str,
    target_device: str,
    image_mapper_type: str,
    geometry: Any,
    subarray: Any,
) -> tuple[ImageMapperModule | None, dict[str, Any], tuple[int, ...]]:
    """Resolve mapper module, dummy input tensor shape, and ONNX metadata fields."""
    inferred_channels = [
        _infer_pytorch_channels(m, cfg) for m, cfg in zip(models, ctlearn_configs)
    ]
    non_null_channels = {c for c in inferred_channels if c is not None}
    if len(non_null_channels) > 1:
        raise ValueError(
            f"Incompatible input channel counts across models: {sorted(non_null_channels)}."
        )
    model_channels = next(iter(non_null_channels), None)

    # Resolve channel count first so ImageMapperModule can optionally receive n_channels
    prelim_channels: int | None = model_channels
    if input_shape is not None:
        prelim_channels = int(input_shape[0])

    mapper_module: ImageMapperModule | None = None
    mapper_type: str | None = None
    mapper_mode_resolved = "none"
    n_pixels: int | None = None
    spatial_shape: tuple[int, int] | None = None

    if image_mapper is not None:
        if isinstance(image_mapper, ImageMapperModule):
            spatial_shape = image_mapper.image_shape
            if embed_mapper:
                mapper_module = image_mapper
                mapper_type = image_mapper.mapper_type
                mapper_mode_resolved = image_mapper.resolved_mode
                n_pixels = image_mapper.n_pixels
                if mapper_type is not None:
                    if mapper_type == "HexagdlyMapper" and conv_backend != "hexagdly":
                        raise ValueError(
                            "Mismatch between image_mapper_type='HexagdlyMapper' and "
                            f"conv_backend={conv_backend!r}."
                        )
                    if mapper_type != "HexagdlyMapper" and conv_backend == "hexagdly":
                        raise ValueError(
                            f"Mismatch between image_mapper_type={mapper_type!r} and "
                            "conv_backend='hexagdly'."
                        )
        elif hasattr(image_mapper, "mapping_table"):
            validate_conv_backend(
                {type(image_mapper).__name__: image_mapper}, conv_backend
            )
            spatial_shape = _normalize_mapper_shape(image_mapper.image_shape)
            if embed_mapper:
                mapper_type = type(image_mapper).__name__
                n_pixels = int(image_mapper.n_pixels)
                mapper_module = ImageMapperModule.from_image_mapper(
                    image_mapper,
                    n_channels=prelim_channels,
                    channels_first=True,
                    mode=mapper_mode,
                    target_device=target_device,
                )
                mapper_mode_resolved = mapper_module.resolved_mode
        else:
            raise TypeError(
                "image_mapper must be an ImageMapperModule or dl1_data_handler "
                f"ImageMapper with a mapping_table, got {type(image_mapper).__name__!r}."
            )
    elif embed_mapper:
        mapper_module = _build_default_mapper_for_export(
            image_mapper_type=image_mapper_type,
            geometry=geometry,
            subarray=subarray,
            n_channels=prelim_channels,
            mapper_mode=mapper_mode,
            target_device=target_device,
            conv_backend=conv_backend,
        )
        mapper_type = mapper_module.mapper_type
        mapper_mode_resolved = mapper_module.resolved_mode
        n_pixels = mapper_module.n_pixels
        spatial_shape = mapper_module.image_shape

    if input_shape is not None:
        if embed_mapper:
            if len(input_shape) == 2:
                n_channels, p_in = int(input_shape[0]), int(input_shape[1])
                if p_in != n_pixels:
                    raise ValueError(
                        f"input_shape={input_shape} does not match image_mapper.n_pixels={n_pixels}."
                    )
            elif len(input_shape) == 3:
                n_channels = int(input_shape[0])
                h_in, w_in = int(input_shape[1]), int(input_shape[2])
                if (h_in, w_in) != spatial_shape:
                    raise ValueError(
                        f"input_shape={input_shape} spatial dims do not match "
                        f"image_mapper shape={spatial_shape}."
                    )
            else:
                raise ValueError(
                    f"Expected input_shape of length 2 or 3, got {input_shape}."
                )
        else:
            if len(input_shape) != 3:
                raise ValueError(
                    f"Expected PyTorch input_shape (C, H, W), got {input_shape}."
                )
            n_channels = int(input_shape[0])
            spatial_shape = (int(input_shape[1]), int(input_shape[2]))
    else:
        n_channels = model_channels
        if n_channels is None:
            raise ValueError(
                "Could not infer input channel count from model; pass input_shape=(C, H, W) explicitly."
            )

    if model_channels is not None and n_channels != model_channels:
        raise ValueError(
            f"Requested input channels ({n_channels}) do not match model first layer ({model_channels})."
        )

    if not embed_mapper and spatial_shape is None:
        for cfg in ctlearn_configs:
            spatial_shape = _infer_spatial_shape_from_config(cfg)
            if spatial_shape is not None:
                break
        if spatial_shape is None:
            spatial_shape = (55, 55) if conv_backend == "hexagdly" else (110, 110)

    assert spatial_shape is not None
    if embed_mapper:
        assert n_pixels is not None
        dummy_shape = (2, n_channels, n_pixels)
    else:
        dummy_shape = (2, n_channels, spatial_shape[0], spatial_shape[1])

    meta = {
        "ctlearn_version": ctlearn_version,
        "embedded_mapper": bool(embed_mapper),
        "mapper_mode": mapper_mode_resolved,
        "mapper_type": mapper_type,
        "n_pixels": n_pixels,
        "image_shape": [spatial_shape[0], spatial_shape[1]],
        "n_channels": int(n_channels),
        "conv_backend": conv_backend,
        "source_framework": "pytorch",
        "type_output_is_logits": True,
        "channels_first": True,
    }
    return mapper_module, meta, dummy_shape


def _resolve_ort_intra_op_threads(intra_op_num_threads: int | None = None) -> int:
    """Resolve explicit ONNX Runtime intra-op threads to avoid cgroup affinity warnings."""
    if intra_op_num_threads is not None:
        return max(1, int(intra_op_num_threads))
    if "OMP_NUM_THREADS" in os.environ:
        try:
            omp_threads = int(os.environ["OMP_NUM_THREADS"])
            if omp_threads >= 1:
                return omp_threads
        except ValueError:
            pass
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_count = len(os.sched_getaffinity(0))
            if affinity_count >= 1:
                return affinity_count
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def _create_cpu_validation_session(onnx_path: Path):
    """Create a quiet CPU ONNX Runtime session with explicit intra-op thread count."""
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3
    sess_options.intra_op_num_threads = _resolve_ort_intra_op_threads()
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _validate_onnx_parity(
    onnx_path: Path,
    wrapper: nn.Module,
    dummy_shape: tuple[int, ...],
    input_name: str,
    output_names: list[str],
    *,
    rtol: float,
    atol: float,
) -> None:
    """Validate ONNX Runtime numerical parity against PyTorch across batch sizes."""
    sess = _create_cpu_validation_session(onnx_path)
    rng = np.random.default_rng(0)

    for batch_size in (1, 4):
        test_shape = (batch_size, *dummy_shape[1:])
        np_input = rng.standard_normal(size=test_shape).astype(np.float32)
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(np_input))
        pt_outputs = (
            [pt_out.cpu().numpy()]
            if isinstance(pt_out, torch.Tensor)
            else [t.cpu().numpy() for t in pt_out]
        )
        ort_outputs = sess.run(output_names, {input_name: np_input})

        if len(ort_outputs) != len(pt_outputs):
            raise AssertionError(
                f"ONNX output count ({len(ort_outputs)}) != PyTorch output count ({len(pt_outputs)})."
            )
        for name, ort_arr, pt_arr in zip(output_names, ort_outputs, pt_outputs):
            np.testing.assert_allclose(
                ort_arr,
                pt_arr,
                rtol=rtol,
                atol=atol,
                err_msg=f"ONNX parity mismatch for output '{name}' at batch_size={batch_size}",
            )


def _export_wrapped_torch_to_onnx(
    wrapper: nn.Module,
    output_path: str | Path,
    *,
    dummy_shape: tuple[int, ...],
    input_name: str,
    output_names: list[str],
    metadata: dict[str, Any],
    opset_version: int,
    fp16: bool,
    validate: bool,
    rtol: float | None,
    atol: float | None,
) -> Path:
    """Export a prepared PyTorch wrapper module to ONNX with metadata and validation."""
    onnx = _import_onnx()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper.eval()
    dummy_input = torch.randn(*dummy_shape, dtype=torch.float32)
    dynamic_axes = {input_name: {0: "batch_size"}}
    for out_name in output_names:
        dynamic_axes[out_name] = {0: "batch_size"}

    buf = io.BytesIO()
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": [input_name],
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (dummy_input,),
            buf,
            **export_kwargs,
        )

    onnx_model = onnx.load_model_from_string(buf.getvalue())
    metadata["precision"] = "fp16" if fp16 else "fp32"
    embed_onnx_metadata(onnx_model, metadata)
    if fp16:
        convert_onnx_to_fp16(onnx_model, output_path=out_path)
    else:
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, str(out_path))

    if validate:
        resolved_rtol = (
            rtol
            if rtol is not None
            else (_DEFAULT_FP16_RTOL if fp16 else _DEFAULT_FP32_RTOL)
        )
        resolved_atol = (
            atol
            if atol is not None
            else (_DEFAULT_FP16_ATOL if fp16 else _DEFAULT_FP32_ATOL)
        )
        _validate_onnx_parity(
            out_path,
            wrapper,
            dummy_shape,
            input_name,
            output_names,
            rtol=resolved_rtol,
            atol=resolved_atol,
        )

    return out_path


def export_pytorch_to_onnx(
    model_path: str | Path | nn.Module | Mapping[str, Any],
    output_path: str | Path,
    *,
    input_shape: tuple[int, ...] | None = None,
    image_mapper: Any = None,
    mapper: Any = None,
    embed_mapper: bool = False,
    mapper_mode: str = "auto",
    target_device: str = "auto",
    image_mapper_type: str = "BilinearMapper",
    geometry: Any = None,
    subarray: Any = None,
    include_features: bool = False,
    fp16: bool = False,
    opset_version: int = 17,
    validate: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
) -> Path:
    """Export a single PyTorch CTLearn model or checkpoint to ONNX.

    Parameters
    ----------
    model_path : str, pathlib.Path, torch.nn.Module, or dict
        Path to a saved PyTorch CTLearn checkpoint (``.pth``/``.pt``), a
        loaded checkpoint dictionary, or an ``nn.Module``.
    output_path : str or pathlib.Path
        Destination ``.onnx`` file path.
    input_shape : tuple of int, optional
        Input tensor shape ``(C, H, W)`` (or ``(C, P)`` when ``embed_mapper=True``).
        Inferred from the model/config/mapper when ``None``.
    image_mapper : ImageMapper or ImageMapperModule, optional
        Mapper instance used to infer spatial size and, when ``embed_mapper=True``,
        build the in-graph ``ImageMapperModule``.
    mapper : ImageMapper or ImageMapperModule, optional
        Alias for ``image_mapper``.
    embed_mapper : bool, default=False
        Whether to embed ``ImageMapperModule`` directly into the ONNX graph.
        When ``True`` and ``image_mapper`` is ``None``, automatically constructs
        one from ``geometry``/``subarray`` (defaulting to bundled LST-1).
    mapper_mode : {"auto", "gather", "dense", "compressed_dense"}, default="auto"
        In-graph mapping strategy when embedding a mapper.
    target_device : {"auto", "cpu", "cuda", "gpu", "tensorrt", "trt"}, default="auto"
        Target execution hint passed to ``ImageMapperModule`` when ``mapper_mode="auto"``.
    image_mapper_type : str, default="BilinearMapper"
        Mapper class name when auto-constructing from geometry/subarray.
    geometry : CameraGeometry, optional
        Camera geometry used when auto-constructing an embedded mapper.
    subarray : SubarrayDescription, optional
        Subarray description used when auto-constructing an embedded mapper.
    include_features : bool, default=False
        Whether to include backbone feature vectors as an ONNX graph output.
    fp16 : bool, default=False
        Compress eligible float weights in the exported ONNX graph to FP16.
    opset_version : int, default=17
        ONNX opset version.
    validate : bool, default=True
        Verify ONNX Runtime numerical parity against PyTorch.
    rtol, atol : float, optional
        Relative and absolute tolerances for parity validation. Defaults to
        ``(1e-3, 1e-4)`` for FP32 and ``(5e-2, 1e-2)`` for FP16.

    Returns
    -------
    pathlib.Path
        Path to the exported ``.onnx`` model file.
    """
    resolved_mapper = image_mapper if image_mapper is not None else mapper
    model, ctlearn_config = _load_pytorch_checkpoint(model_path)
    task_names = infer_pytorch_task_names(model, ctlearn_config)
    conv_backend = model_conv_backend(model)

    mapper_module, meta, dummy_shape = _prepare_mapper_and_shapes(
        models=[model],
        ctlearn_configs=[ctlearn_config],
        conv_backend=conv_backend,
        input_shape=input_shape,
        image_mapper=resolved_mapper,
        embed_mapper=embed_mapper,
        mapper_mode=mapper_mode,
        target_device=target_device,
        image_mapper_type=image_mapper_type,
        geometry=geometry,
        subarray=subarray,
    )

    with torch.no_grad():
        probe_spatial = (
            mapper_module.image_shape
            if mapper_module is not None
            else (dummy_shape[2], dummy_shape[3])
        )
        probe_in = torch.zeros(1, dummy_shape[1], *probe_spatial, dtype=torch.float32)
        probe_out = model(probe_in)
        has_features = isinstance(probe_out, tuple) and len(probe_out) == 2

    effective_include_features = bool(include_features and has_features)
    wrapper = MappedCTLearnWrapper(
        mapper_module=mapper_module,
        base_model=model,
        task_names=task_names,
        include_features=effective_include_features,
    )

    prediction_output_names = {task: task for task in task_names}
    feature_output_names: dict[str, str] = {}
    output_names = list(task_names)
    if effective_include_features:
        for task in task_names:
            feature_output_names[task] = "features"
        output_names.append("features")

    input_name = "raw_image" if embed_mapper else "image"
    meta.update(
        {
            "task_names": task_names,
            "include_features": effective_include_features,
            "output_names": output_names,
            "prediction_output_names": prediction_output_names,
            "feature_output_names": feature_output_names,
            "ctlearn_config": ctlearn_config,
        }
    )

    return _export_wrapped_torch_to_onnx(
        wrapper,
        output_path,
        dummy_shape=dummy_shape,
        input_name=input_name,
        output_names=output_names,
        metadata=meta,
        opset_version=opset_version,
        fp16=fp16,
        validate=validate,
        rtol=rtol,
        atol=atol,
    )


def export_multi_task_to_onnx(
    model_paths_by_task: Mapping[str, str | Path | nn.Module | Mapping[str, Any]],
    output_path: str | Path,
    *,
    input_shape: tuple[int, ...] | None = None,
    image_mapper: Any = None,
    mapper: Any = None,
    embed_mapper: bool = False,
    mapper_mode: str = "auto",
    target_device: str = "auto",
    image_mapper_type: str = "BilinearMapper",
    geometry: Any = None,
    subarray: Any = None,
    include_features: bool = False,
    fp16: bool = False,
    opset_version: int = 17,
    validate: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
) -> Path:
    """Export 1..N PyTorch CTLearn task models into a single shared-input ONNX graph.

    When ``embed_mapper=True``, a single ``ImageMapperModule`` is shared across
    all task backbones so raw pixel-to-image mapping executes only once per batch.
    Shared multi-head checkpoints referenced across multiple tasks are also
    deduplicated so the backbone executes once.
    """
    if not model_paths_by_task:
        raise ValueError("model_paths_by_task must not be empty.")

    resolved_mapper = image_mapper if image_mapper is not None else mapper
    models_by_task: dict[str, nn.Module] = {}
    configs: list[dict[str, Any]] = []
    loaded_by_key: dict[str, tuple[nn.Module, dict[str, Any]]] = {}

    for task, target in model_paths_by_task.items():
        if isinstance(target, (str, Path)):
            resolved = str(Path(target).resolve())
            if resolved not in loaded_by_key:
                loaded_by_key[resolved] = _load_pytorch_checkpoint(target)
            model, cfg = loaded_by_key[resolved]
        else:
            model, cfg = _load_pytorch_checkpoint(target)
        models_by_task[task] = model
        configs.append(cfg)

    models_list = list(models_by_task.values())
    backends = {model_conv_backend(m) for m in models_list}
    if len(backends) > 1:
        raise ValueError(
            f"All models in multi-task export must share the same conv_backend; got {sorted(backends)}."
        )
    conv_backend = next(iter(backends))

    mapper_module, meta, dummy_shape = _prepare_mapper_and_shapes(
        models=models_list,
        ctlearn_configs=configs,
        conv_backend=conv_backend,
        input_shape=input_shape,
        image_mapper=resolved_mapper,
        embed_mapper=embed_mapper,
        mapper_mode=mapper_mode,
        target_device=target_device,
        image_mapper_type=image_mapper_type,
        geometry=geometry,
        subarray=subarray,
    )

    task_names = list(models_by_task.keys())
    with torch.no_grad():
        probe_spatial = (
            mapper_module.image_shape
            if mapper_module is not None
            else (dummy_shape[2], dummy_shape[3])
        )
        probe_in = torch.zeros(1, dummy_shape[1], *probe_spatial, dtype=torch.float32)
        has_features_by_task = {}
        for task, model in models_by_task.items():
            probe_out = model(probe_in)
            has_features_by_task[task] = (
                isinstance(probe_out, tuple) and len(probe_out) == 2
            )

    effective_include_features = bool(
        include_features and all(has_features_by_task.values())
    )
    wrapper = MultiTaskCTLearnWrapper(
        models_by_task=models_by_task,
        mapper_module=mapper_module,
        include_features=effective_include_features,
    )

    prediction_output_names = {task: task for task in task_names}
    feature_output_names: dict[str, str] = {}
    output_names = list(task_names)
    if effective_include_features:
        unique_models = {id(m) for m in models_list}
        if len(unique_models) == 1:
            for task in task_names:
                feature_output_names[task] = "features"
            output_names.append("features")
        else:
            seen_model_ids: dict[int, str] = {}
            for task, model in models_by_task.items():
                mid = id(model)
                if mid not in seen_model_ids:
                    feat_name = f"{task}_features"
                    seen_model_ids[mid] = feat_name
                    output_names.append(feat_name)
                feature_output_names[task] = seen_model_ids[mid]

    merged_config: dict[str, Any] = {}
    for cfg in configs:
        for k, v in cfg.items():
            if k not in merged_config:
                merged_config[k] = v

    input_name = "raw_image" if embed_mapper else "image"
    meta.update(
        {
            "task_names": task_names,
            "include_features": effective_include_features,
            "output_names": output_names,
            "prediction_output_names": prediction_output_names,
            "feature_output_names": feature_output_names,
            "ctlearn_config": merged_config,
        }
    )

    return _export_wrapped_torch_to_onnx(
        wrapper,
        output_path,
        dummy_shape=dummy_shape,
        input_name=input_name,
        output_names=output_names,
        metadata=meta,
        opset_version=opset_version,
        fp16=fp16,
        validate=validate,
        rtol=rtol,
        atol=atol,
    )


def export_keras_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    *,
    image_mapper: Any = None,
    embed_mapper: bool = False,
    image_mapper_type: str = "BilinearMapper",
    geometry: Any = None,
    subarray: Any = None,
    include_features: bool = False,
    fp16: bool = False,
    opset_version: int = 17,
    validate: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
) -> Path:
    """Export a Keras CTLearn model (``.keras``/``.h5``) to ONNX via ``tf2onnx``."""
    try:
        import tf2onnx  # type: ignore[import-not-found]
    except ImportError as err:
        raise ImportError(
            "Optional dependency 'tf2onnx' is required to export Keras models to ONNX. "
            "Install it with: pip install tf2onnx"
        ) from err

    onnx = _import_onnx()
    import keras
    import tensorflow as tf

    model = keras.saving.load_model(str(model_path))
    conv_backend = model_conv_backend(model)
    input_shape = tuple(model.input_shape[1:])  # (H, W, C)
    if len(input_shape) != 3:
        raise ValueError(
            f"Expected 3D Keras input_shape (H, W, C), got {model.input_shape}."
        )
    height, width, n_channels = map(int, input_shape)

    if image_mapper is not None and not isinstance(image_mapper, ImageMapperModule):
        validate_conv_backend({type(image_mapper).__name__: image_mapper}, conv_backend)
        if _normalize_mapper_shape(image_mapper.image_shape) != (height, width):
            raise ValueError(
                f"Keras model shape {(height, width)} does not match "
                f"image_mapper.image_shape={image_mapper.image_shape}."
            )

    if isinstance(model.layers[-1], keras.layers.Softmax):
        task_names = ["type"]
    elif isinstance(model.output, dict):
        task_names = list(model.output.keys())
    else:
        task_names = [model.layers[-1].name]

    export_model = model
    if include_features:
        backbone = model.get_layer(index=1)
        head_in = keras.Input(model.layers[2].input.shape[1:])
        x_head = head_in
        for layer in model.layers[2:]:
            x_head = layer(x_head)
        head = keras.Model(inputs=head_in, outputs=x_head)
        inp = keras.Input(shape=input_shape, name="image")
        feats = backbone(inp)
        preds = head(feats)
        pred_list = list(preds.values()) if isinstance(preds, dict) else [preds]
        export_model = keras.Model(inputs=inp, outputs=pred_list + [feats])

    n_pixels: int | None = None
    mapper_type: str | None = None
    mapper_mode_resolved = "none"
    if embed_mapper:
        if image_mapper is None:
            helper_mapper = _build_default_mapper_for_export(
                image_mapper_type=image_mapper_type,
                geometry=geometry,
                subarray=subarray,
                n_channels=n_channels,
                mapper_mode="gather",
                target_device="cpu",
                conv_backend=conv_backend,
            )
        elif isinstance(image_mapper, ImageMapperModule):
            if image_mapper.resolved_mode != "gather":
                raise ValueError(
                    "Keras ONNX embedding requires a gather-mode ImageMapperModule."
                )
            helper_mapper = image_mapper
        else:
            helper_mapper = ImageMapperModule.from_image_mapper(
                image_mapper, mode="gather"
            )
        if helper_mapper.image_shape != (height, width):
            raise ValueError(
                f"Keras model shape {(height, width)} does not match "
                f"image_mapper shape={helper_mapper.image_shape}."
            )
        n_pixels = helper_mapper.n_pixels
        mapper_type = helper_mapper.mapper_type
        mapper_mode_resolved = "gather"
        flat_idx = np.asarray(helper_mapper.indices.numpy(), dtype=np.int32)
        weights_arr = np.asarray(helper_mapper.weights.numpy(), dtype=np.float32)

        raw_in = keras.Input(shape=(n_channels, n_pixels), name="raw_image")
        gathered = keras.ops.take(raw_in, flat_idx, axis=2)
        gathered = keras.ops.reshape(
            gathered, (-1, n_channels, height * width, helper_mapper.k_max)
        )
        mapped = keras.ops.sum(gathered * weights_arr, axis=-1)
        mapped = keras.ops.reshape(mapped, (-1, n_channels, height, width))
        mapped_nhwc = keras.ops.transpose(mapped, (0, 2, 3, 1))
        export_model = keras.Model(inputs=raw_in, outputs=export_model(mapped_nhwc))

    in_spec_shape = (
        (None, n_channels, n_pixels)
        if embed_mapper
        else (None, height, width, n_channels)
    )
    in_name = "raw_image" if embed_mapper else "image"
    input_signature = [tf.TensorSpec(in_spec_shape, tf.float32, name=in_name)]
    onnx_model, _ = tf2onnx.convert.from_keras(
        export_model,
        input_signature=input_signature,
        opset=opset_version,
    )

    output_names = [out.name for out in onnx_model.graph.output]
    prediction_output_names = {
        task: out_name for task, out_name in zip(task_names, output_names)
    }
    feature_output_names: dict[str, str] = {}
    if include_features and len(output_names) > len(task_names):
        for task in task_names:
            feature_output_names[task] = output_names[-1]

    meta = {
        "ctlearn_version": ctlearn_version,
        "task_names": task_names,
        "embedded_mapper": bool(embed_mapper),
        "mapper_mode": mapper_mode_resolved,
        "mapper_type": mapper_type,
        "n_pixels": n_pixels,
        "image_shape": [height, width],
        "n_channels": n_channels,
        "include_features": bool(include_features),
        "conv_backend": conv_backend,
        "precision": "fp16" if fp16 else "fp32",
        "output_names": output_names,
        "prediction_output_names": prediction_output_names,
        "feature_output_names": feature_output_names,
        "source_framework": "keras",
        "type_output_is_logits": False,
        "channels_first": bool(embed_mapper),
    }
    embed_onnx_metadata(onnx_model, meta)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fp16:
        convert_onnx_to_fp16(onnx_model, output_path=out_path)
    else:
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, str(out_path))

    if validate:
        resolved_rtol = (
            rtol
            if rtol is not None
            else (_DEFAULT_FP16_RTOL if fp16 else _DEFAULT_FP32_RTOL)
        )
        resolved_atol = (
            atol
            if atol is not None
            else (_DEFAULT_FP16_ATOL if fp16 else _DEFAULT_FP32_ATOL)
        )
        sess = _create_cpu_validation_session(out_path)
        rng = np.random.default_rng(0)
        for batch_size in (1, 4):
            shape = (
                (batch_size, n_channels, n_pixels)
                if embed_mapper
                else (batch_size, height, width, n_channels)
            )
            arr = rng.standard_normal(size=shape).astype(np.float32)
            keras_out = export_model(arr, training=False)
            if isinstance(keras_out, dict):
                keras_outputs = [np.asarray(keras_out[t]) for t in task_names]
            elif isinstance(keras_out, (list, tuple)):
                keras_outputs = [np.asarray(v) for v in keras_out]
            else:
                keras_outputs = [np.asarray(keras_out)]
            ort_outputs = sess.run(output_names, {in_name: arr})
            for ort_arr, keras_arr in zip(ort_outputs, keras_outputs):
                np.testing.assert_allclose(
                    ort_arr, keras_arr, rtol=resolved_rtol, atol=resolved_atol
                )

    return out_path
