"""ONNX Runtime and TensorRT inference engines for CTLearn."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ctlearn.inference.export import read_onnx_metadata

__all__ = [
    "BaseInferenceEngine",
    "ONNXInferenceEngine",
    "TensorRTInferenceEngine",
    "build_trt_engine_from_onnx",
    "compute_file_sha256",
    "compute_trt_cache_key",
    "get_trt_cache_path",
    "load_inference_engine",
    "read_engine_metadata",
]


def _is_cuda_available() -> bool:
    """Return True if PyTorch reports an accessible CUDA device."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError):
        return False


def _sanitize_token(value: str) -> str:
    """Sanitize hardware/version strings for safe cache file names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def compute_trt_cache_key(
    onnx_path: str | Path,
    *,
    gpu_name: str,
    sm_arch: str,
    trt_version: str,
    precision: str,
    batch_profile: tuple[int, int, int],
    onnx_sha256: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache key for a TensorRT engine build.

    The cache key incorporates ``(onnx_sha256, gpu_name, sm_arch, trt_version,
    precision, batch_profile)`` so any change in model weights, target GPU
    architecture, TensorRT version, precision, or dynamic batch profile yields a
    distinct cache entry.
    """
    file_hash = onnx_sha256 or compute_file_sha256(onnx_path)
    payload = json.dumps(
        {
            "onnx_sha256": file_hash,
            "gpu_name": gpu_name,
            "sm_arch": sm_arch,
            "trt_version": trt_version,
            "precision": precision.lower(),
            "batch_profile": [int(x) for x in batch_profile],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_trt_cache_path(
    onnx_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    gpu_name: str,
    sm_arch: str,
    trt_version: str,
    precision: str,
    batch_profile: tuple[int, int, int],
    onnx_sha256: str | None = None,
) -> Path:
    """Return the deterministic cached TensorRT ``.engine`` file path."""
    onnx_file = Path(onnx_path)
    file_hash = onnx_sha256 or compute_file_sha256(onnx_file)
    cache_key = compute_trt_cache_key(
        onnx_file,
        gpu_name=gpu_name,
        sm_arch=sm_arch,
        trt_version=trt_version,
        precision=precision,
        batch_profile=batch_profile,
        onnx_sha256=file_hash,
    )
    if cache_dir is not None:
        base_dir = Path(cache_dir)
    else:
        env_dir = os.environ.get("CTLEARN_TRT_CACHE_DIR")
        if env_dir:
            base_dir = Path(env_dir)
        elif os.access(onnx_file.parent, os.W_OK):
            base_dir = onnx_file.parent / ".trt_cache"
        else:
            base_dir = Path.home() / ".cache" / "ctlearn" / "tensorrt"

    stem = _sanitize_token(onnx_file.stem)
    trt_tag = _sanitize_token(trt_version.split(".")[0])
    sm_tag = _sanitize_token(sm_arch)
    min_b, opt_b, max_b = batch_profile
    filename = (
        f"{stem}_{sm_tag}_trt{trt_tag}_{precision.lower()}_"
        f"b{min_b}-{opt_b}-{max_b}_{cache_key[:16]}.engine"
    )
    return base_dir / filename


def _sidecar_metadata_path(engine_path: str | Path) -> Path:
    """Return path to the JSON metadata sidecar associated with a TRT engine."""
    path = Path(engine_path)
    return path.with_suffix(f"{path.suffix}.meta.json")


def read_engine_metadata(model_path: str | Path) -> dict[str, Any]:
    """Read CTLearn metadata from an ``.onnx`` model or ``.engine``/``.trt`` sidecar."""
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        return read_onnx_metadata(path)

    sidecar = _sidecar_metadata_path(path)
    if sidecar.exists():
        with open(sidecar, encoding="utf-8") as handle:
            meta = json.load(handle)
        return _normalize_metadata_defaults(meta)

    return _normalize_metadata_defaults({})


def _normalize_metadata_defaults(meta: dict[str, Any]) -> dict[str, Any]:
    """Ensure required metadata keys exist with consistent Python types."""
    normalized = dict(meta)
    normalized.setdefault("embedded_mapper", False)
    normalized.setdefault("mapper_mode", "none")
    normalized.setdefault("include_features", False)
    normalized.setdefault("conv_backend", "square")
    normalized.setdefault("precision", "fp32")
    normalized.setdefault("source_framework", "pytorch")
    normalized.setdefault(
        "type_output_is_logits", normalized["source_framework"] == "pytorch"
    )
    normalized.setdefault("channels_first", True)
    normalized.setdefault("task_names", [])
    normalized.setdefault("output_names", [])
    normalized.setdefault("prediction_output_names", {})
    normalized.setdefault("feature_output_names", {})
    normalized.setdefault("n_pixels", None)
    normalized.setdefault("n_channels", None)
    normalized.setdefault("image_shape", None)
    normalized.setdefault("input_name", "input")
    normalized.setdefault("input_shape", [])
    if isinstance(normalized.get("image_shape"), int):
        side = normalized["image_shape"]
        normalized["image_shape"] = [side, side]
    return normalized


class BaseInferenceEngine:
    """Shared metadata inspection and output formatting for CTLearn inference engines."""

    def __init__(self, model_path: str | Path, metadata: dict[str, Any]) -> None:
        self.model_path = Path(model_path)
        self.metadata = _normalize_metadata_defaults(metadata)

    @property
    def embedded_mapper(self) -> bool:
        """Whether an ``ImageMapperModule`` is embedded inside the graph."""
        return bool(self.metadata.get("embedded_mapper", False))

    @property
    def mapper_mode(self) -> str:
        """Resolved embedded mapper execution mode (``'none'`` if absent)."""
        return str(self.metadata.get("mapper_mode", "none"))

    @property
    def include_features(self) -> bool:
        """Whether backbone feature vectors are produced as graph outputs."""
        return bool(self.metadata.get("include_features", False))

    @property
    def conv_backend(self) -> str:
        """Convolution backend used to construct the exported model."""
        return str(self.metadata.get("conv_backend", "square"))

    @property
    def precision(self) -> str:
        """Exported/built model precision label."""
        return str(self.metadata.get("precision", "fp32"))

    @property
    def task_names(self) -> list[str]:
        """Ordered prediction task names."""
        return list(self.metadata.get("task_names", []))

    @property
    def n_channels(self) -> int | None:
        """Expected input channel count, if known."""
        val = self.metadata.get("n_channels")
        return int(val) if val is not None else None

    @property
    def n_pixels(self) -> int | None:
        """Expected raw camera pixel count when ``embedded_mapper=True``."""
        val = self.metadata.get("n_pixels")
        return int(val) if val is not None else None

    @property
    def image_shape(self) -> tuple[int, int] | None:
        """Expected 2D mapped spatial dimensions ``(H, W)``, if known."""
        shape = self.metadata.get("image_shape")
        if shape is None:
            return None
        if isinstance(shape, int):
            return (shape, shape)
        return (int(shape[0]), int(shape[1]))

    @property
    def channels_first(self) -> bool:
        """Whether the model input uses channels-first layout."""
        return bool(self.metadata.get("channels_first", True))

    @property
    def type_output_is_logits(self) -> bool:
        """Whether ``type`` task predictions are unnormalized logits."""
        return bool(self.metadata.get("type_output_is_logits", True))

    @property
    def input_name(self) -> str:
        """Primary input tensor name."""
        return str(self.metadata.get("input_name", "input"))

    @property
    def input_shape(self) -> list[int | str | None]:
        """Graph input tensor shape descriptor."""
        return list(self.metadata.get("input_shape", []))

    @property
    def output_names(self) -> list[str]:
        """Ordered graph output tensor names."""
        return list(self.metadata.get("output_names", []))

    @property
    def prediction_output_names(self) -> dict[str, str]:
        """Mapping from task name to graph output tensor name."""
        return dict(self.metadata.get("prediction_output_names", {}))

    @property
    def feature_output_names(self) -> dict[str, str]:
        """Mapping from task name to feature output tensor name."""
        return dict(self.metadata.get("feature_output_names", {}))

    def _format_outputs(
        self,
        raw_outputs: dict[str, np.ndarray],
        *,
        task: str | None = None,
        as_dict: bool = False,
    ) -> tuple[
        np.ndarray | dict[str, np.ndarray] | None, np.ndarray | dict[str, np.ndarray]
    ]:
        """Format raw named outputs into ``(features_or_None, preds_dict_or_array)``."""
        pred_map = self.prediction_output_names
        if not pred_map:
            pred_map = {name: name for name in self.output_names}

        feat_map = self.feature_output_names

        if task is not None:
            if task not in pred_map:
                raise KeyError(
                    f"Task '{task}' not found in engine outputs {list(pred_map.keys())}."
                )
            preds = raw_outputs[pred_map[task]]
            features: np.ndarray | dict[str, np.ndarray] | None = None
            if self.include_features and feat_map:
                feat_name = feat_map.get(task) or next(iter(feat_map.values()))
                features = raw_outputs[feat_name]
            return features, preds

        preds_dict = {t: raw_outputs[out_name] for t, out_name in pred_map.items()}
        if not as_dict and len(preds_dict) == 1:
            preds_out: np.ndarray | dict[str, np.ndarray] = next(
                iter(preds_dict.values())
            )
        else:
            preds_out = preds_dict

        features_out: np.ndarray | dict[str, np.ndarray] | None = None
        if self.include_features and feat_map:
            unique_feat_names = list(dict.fromkeys(feat_map.values()))
            if not as_dict and len(unique_feat_names) == 1:
                features_out = raw_outputs[unique_feat_names[0]]
            else:
                features_out = {t: raw_outputs[fname] for t, fname in feat_map.items()}

        return features_out, preds_out

    def predict(
        self,
        inputs: np.ndarray,
        *,
        task: str | None = None,
        as_dict: bool = False,
    ) -> tuple[
        np.ndarray | dict[str, np.ndarray] | None, np.ndarray | dict[str, np.ndarray]
    ]:
        """Run inference on an input batch."""
        raise NotImplementedError

    def predict_dict(
        self,
        inputs: np.ndarray,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray]]:
        """Run inference and always return dictionaries keyed by task name."""
        features, preds = self.predict(inputs, as_dict=True)
        assert isinstance(preds, dict)
        assert features is None or isinstance(features, dict)
        return features, preds

    def __call__(
        self,
        inputs: np.ndarray,
        *,
        task: str | None = None,
        as_dict: bool = False,
    ) -> tuple[
        np.ndarray | dict[str, np.ndarray] | None, np.ndarray | dict[str, np.ndarray]
    ]:
        return self.predict(inputs, task=task, as_dict=as_dict)


class ONNXInferenceEngine(BaseInferenceEngine):
    """ONNX Runtime inference backend with execution provider auto-negotiation.

    Parameters
    ----------
    model_path : str or pathlib.Path
        Path to an ``.onnx`` model file.
    providers : sequence of (str or tuple), optional
        Explicit ONNX Runtime execution providers. If ``None``, auto-negotiates
        from ``TensorrtExecutionProvider``, ``CUDAExecutionProvider``, and
        ``CPUExecutionProvider`` based on runtime availability.
    sess_options : onnxruntime.SessionOptions or None, optional
        Optional ONNX Runtime session options.
    intra_op_num_threads : int or None, optional
        Intra-op thread count; defaults to ``OMP_NUM_THREADS`` if set.
    inter_op_num_threads : int or None, optional
        Inter-op thread count.
    graph_optimization_level : {"disable", "basic", "extended", "all"}, default="all"
        ONNX Runtime graph optimization level.
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
        *,
        sess_options: Any = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        graph_optimization_level: str = "all",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise ImportError(
                "Optional dependency 'onnxruntime' is required for ONNX inference. "
                "Install it with: pip install 'ctlearn[onnx]'."
            ) from err

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: '{path}'.")

        meta = read_onnx_metadata(path)
        super().__init__(path, meta)

        if sess_options is None:
            sess_options = ort.SessionOptions()
            opt_levels = {
                "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            }
            level_key = graph_optimization_level.lower()
            if level_key not in opt_levels:
                raise ValueError(
                    f"Invalid graph_optimization_level {graph_optimization_level!r}; "
                    f"expected one of {tuple(opt_levels)}."
                )
            sess_options.graph_optimization_level = opt_levels[level_key]

            if intra_op_num_threads is None and "OMP_NUM_THREADS" in os.environ:
                try:
                    intra_op_num_threads = int(os.environ["OMP_NUM_THREADS"])
                except ValueError:
                    intra_op_num_threads = None
            if intra_op_num_threads is not None:
                sess_options.intra_op_num_threads = int(intra_op_num_threads)
            if inter_op_num_threads is not None:
                sess_options.inter_op_num_threads = int(inter_op_num_threads)

        auto_negotiated = providers is None
        if providers is None:
            available = set(ort.get_available_providers())
            cuda_ok = _is_cuda_available()
            preferred: list[str] = []
            if cuda_ok and "TensorrtExecutionProvider" in available:
                preferred.append("TensorrtExecutionProvider")
            if cuda_ok and "CUDAExecutionProvider" in available:
                preferred.append("CUDAExecutionProvider")
            if "CPUExecutionProvider" in available or not preferred:
                preferred.append("CPUExecutionProvider")
            selected_providers: list[Any] = preferred
        else:
            selected_providers = list(providers)

        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=selected_providers,
            )
        except Exception:
            if auto_negotiated and selected_providers != ["CPUExecutionProvider"]:
                self.session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            else:
                raise

        self.providers = list(self.session.get_providers())
        session_inputs = self.session.get_inputs()
        session_outputs = self.session.get_outputs()
        if session_inputs:
            self.metadata["input_name"] = session_inputs[0].name
            self.metadata["input_shape"] = list(session_inputs[0].shape)
        if session_outputs and not self.metadata.get("output_names"):
            self.metadata["output_names"] = [out.name for out in session_outputs]
        self._input_dtype = (
            np.float16
            if session_inputs and "float16" in session_inputs[0].type
            else np.float32
        )

    def predict(
        self,
        inputs: np.ndarray,
        *,
        task: str | None = None,
        as_dict: bool = False,
    ) -> tuple[
        np.ndarray | dict[str, np.ndarray] | None, np.ndarray | dict[str, np.ndarray]
    ]:
        """Execute a batch through ONNX Runtime and return ``(features_or_None, preds)``."""
        if hasattr(inputs, "detach"):
            arr = inputs.detach().cpu().numpy()
        else:
            arr = np.asarray(inputs)
        arr = np.ascontiguousarray(arr, dtype=self._input_dtype)

        out_names = self.output_names
        outputs = self.session.run(out_names, {self.input_name: arr})
        raw_outputs = dict(zip(out_names, outputs))
        return self._format_outputs(raw_outputs, task=task, as_dict=as_dict)


def _query_cuda_identity(device_id: int) -> tuple[str, str]:
    """Return ``(gpu_name, sm_arch)`` for ``device_id`` using PyTorch CUDA."""
    import torch

    gpu_name = torch.cuda.get_device_name(device_id)
    major, minor = torch.cuda.get_device_capability(device_id)
    return gpu_name, f"sm_{major}{minor}"


def build_trt_engine_from_onnx(
    onnx_path: str | Path,
    engine_path: str | Path | None = None,
    *,
    precision: str = "fp16",
    min_batch: int = 1,
    opt_batch: int = 256,
    max_batch_size: int = 1024,
    workspace_size_mb: int = 2048,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    device_id: int = 0,
    gpu_name: str | None = None,
    sm_arch: str | None = None,
) -> Path:
    """Build (or load from deterministic cache) a TensorRT ``.engine`` from ONNX.

    Supports TensorRT 8, 10, and 11+ builder APIs, sets optimization profiles
    for dynamic batch inputs, and persists a ``.meta.json`` sidecar alongside
    the serialized engine plan.
    """
    precision_norm = precision.lower()
    if precision_norm not in ("fp16", "fp32"):
        raise ValueError(
            f"Unsupported TensorRT precision '{precision}'; expected 'fp16' or 'fp32'."
        )
    if not (1 <= min_batch <= opt_batch <= max_batch_size):
        raise ValueError(
            f"Invalid batch profile ({min_batch}, {opt_batch}, {max_batch_size}); "
            "must satisfy 1 <= min_batch <= opt_batch <= max_batch_size."
        )

    try:
        import tensorrt as trt
    except ImportError as err:
        raise ImportError(
            "Optional dependency 'tensorrt' is required for TensorRT engine building. "
            "Install it with: pip install 'ctlearn[tensorrt]'."
        ) from err

    src_onnx = Path(onnx_path)
    if not src_onnx.exists():
        raise FileNotFoundError(f"ONNX model not found: '{src_onnx}'.")

    if gpu_name is None or sm_arch is None:
        if not _is_cuda_available():
            raise RuntimeError(
                "TensorRT engine building requires an accessible CUDA GPU, "
                "but torch.cuda.is_available() returned False."
            )
        q_gpu, q_sm = _query_cuda_identity(device_id)
        gpu_name = gpu_name or q_gpu
        sm_arch = sm_arch or q_sm

    batch_profile = (int(min_batch), int(opt_batch), int(max_batch_size))
    cached_path = get_trt_cache_path(
        src_onnx,
        cache_dir=cache_dir,
        gpu_name=gpu_name,
        sm_arch=sm_arch,
        trt_version=str(trt.__version__),
        precision=precision_norm,
        batch_profile=batch_profile,
    )
    target_path = Path(engine_path) if engine_path is not None else cached_path
    sidecar_path = _sidecar_metadata_path(target_path)
    onnx_meta = read_onnx_metadata(src_onnx)

    if not force_rebuild and target_path.exists() and target_path.stat().st_size > 0:
        if not sidecar_path.exists():
            sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_meta = sidecar_path.with_suffix(".meta.json.tmp")
            tmp_meta.write_text(json.dumps(onnx_meta, indent=2), encoding="utf-8")
            os.replace(tmp_meta, sidecar_path)
        return target_path

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    network_flags = 0
    explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    if explicit_batch is not None:
        network_flags |= 1 << int(explicit_batch)

    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if hasattr(parser, "parse_from_file"):
        ok = parser.parse_from_file(str(src_onnx))
    else:
        ok = parser.parse(src_onnx.read_bytes())

    if not ok:
        errors = [
            str(parser.get_error(i)) for i in range(getattr(parser, "num_errors", 0))
        ]
        raise RuntimeError(
            f"TensorRT ONNX parser failed for '{src_onnx}': "
            + ("; ".join(errors) or "unknown error")
        )

    config = builder.create_builder_config()
    workspace_bytes = int(workspace_size_mb) * 1024 * 1024
    if hasattr(trt, "MemoryPoolType") and hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    elif hasattr(config, "max_workspace_size"):
        config.max_workspace_size = workspace_bytes

    if precision_norm == "fp16":
        if hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)
        else:
            warnings.warn(
                f"TensorRT {trt.__version__} does not expose BuilderFlag.FP16 "
                "(strongly-typed mode is active); FP16 compute requires FP16-typed "
                "ONNX layers.",
                RuntimeWarning,
                stacklevel=2,
            )

    min_b, opt_b, max_b = batch_profile
    profile = builder.create_optimization_profile()
    added_dynamic = False
    for idx in range(network.num_inputs):
        inp = network.get_input(idx)
        shape = [int(d) for d in inp.shape]
        if -1 in shape:
            profile.set_shape(
                inp.name,
                tuple(min_b if d == -1 else d for d in shape),
                tuple(opt_b if d == -1 else d for d in shape),
                tuple(max_b if d == -1 else d for d in shape),
            )
            added_dynamic = True
    if added_dynamic:
        config.add_optimization_profile(profile)

    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(
                f"TensorRT failed to build serialized network for '{src_onnx}'."
            )
        plan_bytes = bytes(serialized)
    else:
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError(f"TensorRT failed to build engine for '{src_onnx}'.")
        plan_bytes = bytes(engine.serialize())

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_engine = target_path.with_suffix(".engine.tmp")
    tmp_engine.write_bytes(plan_bytes)
    os.replace(tmp_engine, target_path)

    tmp_meta = sidecar_path.with_suffix(".meta.json.tmp")
    tmp_meta.write_text(json.dumps(onnx_meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, sidecar_path)
    return target_path


class TensorRTInferenceEngine(BaseInferenceEngine):
    """TensorRT 8/10/11+ inference engine supporting ``.onnx`` compilation and ``.engine`` plans.

    Uses PyTorch CUDA tensors for zero-copy device buffer management (no
    ``pycuda`` dependency), pinned host staging, reusable device buffers, and
    both TensorRT 10/11+ (``set_tensor_address`` / ``execute_async_v3``) and
    TensorRT 8 (``execute_async_v2`` / bindings) execution APIs.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        precision: str = "fp16",
        cache_dir: str | Path | None = None,
        min_batch: int = 1,
        opt_batch: int = 256,
        max_batch_size: int | None = None,
        max_batch: int | None = None,
        workspace_size_mb: int | None = None,
        workspace_gb: float | None = None,
        force_rebuild: bool = False,
        device_id: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        resolved_max_batch = (
            max_batch_size
            if max_batch_size is not None
            else (max_batch if max_batch is not None else 1024)
        )
        resolved_workspace_mb = (
            int(workspace_size_mb)
            if workspace_size_mb is not None
            else (int(workspace_gb * 1024) if workspace_gb is not None else 2048)
        )

        precision_norm = precision.lower()
        if precision_norm not in ("fp16", "fp32"):
            raise ValueError(
                f"Unsupported TensorRT precision '{precision}'; expected 'fp16' or 'fp32'."
            )
        if not (1 <= min_batch <= opt_batch <= resolved_max_batch):
            raise ValueError(
                f"Invalid batch profile ({min_batch}, {opt_batch}, {resolved_max_batch}); "
                "must satisfy 1 <= min_batch <= opt_batch <= max_batch_size."
            )

        try:
            import tensorrt as trt
        except ImportError as err:
            raise ImportError(
                "Optional dependency 'tensorrt' is required for TensorRT inference. "
                "Install it with: pip install 'ctlearn[tensorrt]'."
            ) from err

        try:
            import torch
        except ImportError as err:
            raise ImportError(
                "PyTorch is required for TensorRT CUDA tensor buffer management."
            ) from err

        if not torch.cuda.is_available():
            raise RuntimeError(
                "TensorRTInferenceEngine requires an accessible CUDA GPU, "
                "but torch.cuda.is_available() returned False."
            )

        self._trt = trt
        self._torch = torch
        self.device_id = int(device_id)
        self._device = torch.device(f"cuda:{self.device_id}")
        self._precision = precision_norm
        self.batch_profile = (int(min_batch), int(opt_batch), int(resolved_max_batch))
        self.workspace_size_mb = resolved_workspace_mb
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        src_path = Path(model_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Model file not found: '{src_path}'.")

        meta = read_engine_metadata(src_path)
        if metadata:
            meta.update(metadata)
        super().__init__(src_path, meta)

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        if src_path.suffix.lower() == ".onnx":
            self.engine_path = build_trt_engine_from_onnx(
                src_path,
                precision=precision_norm,
                min_batch=min_batch,
                opt_batch=opt_batch,
                max_batch_size=resolved_max_batch,
                workspace_size_mb=resolved_workspace_mb,
                cache_dir=self.cache_dir,
                force_rebuild=force_rebuild,
                device_id=self.device_id,
            )
            self.metadata.update(read_engine_metadata(self.engine_path))
            if metadata:
                self.metadata.update(metadata)
        else:
            self.engine_path = src_path

        plan_bytes = self.engine_path.read_bytes()
        self.engine = self.runtime.deserialize_cuda_engine(plan_bytes)
        if self.engine is None:
            raise RuntimeError(
                f"Failed to deserialize TensorRT engine from '{self.engine_path}'."
            )
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(
                f"Failed to create TensorRT execution context for '{self.engine_path}'."
            )

        self._uses_v3_api = bool(
            isinstance(getattr(self.engine, "num_io_tensors", None), int)
            and hasattr(self.context, "execute_async_v3")
        )
        self.stream = self._create_cuda_stream()
        self._pinned_host_buffers: dict[tuple[str, tuple[int, ...], Any], Any] = {}
        self._device_buffers: dict[tuple[str, tuple[int, ...], Any], Any] = {}
        self._sync_io_metadata()

    def _create_cuda_stream(self):
        """Create a dedicated CUDA stream when running on real GPU, else current stream."""
        torch = self._torch
        try:
            return torch.cuda.Stream(device=self._device)
        except (RuntimeError, AssertionError):
            return torch.cuda.current_stream()

    def _stream_context(self):
        """Return CUDA stream context manager when stream is a real PyTorch CUDA stream."""
        torch = self._torch
        if isinstance(self.stream, torch.cuda.Stream):
            return torch.cuda.stream(self.stream)
        return contextlib.nullcontext()

    def _get_device_buffer(self, name: str, shape: tuple[int, ...], dtype: Any):
        """Return reusable device buffer matching ``(name, shape, dtype)``."""
        key = (name, tuple(shape), dtype)
        buf = self._device_buffers.get(key)
        if buf is None:
            buf = self._torch.empty(shape, dtype=dtype, device=self._device)
            self._device_buffers[key] = buf
        return buf

    def _to_device_tensor(self, name: str, value: Any, dtype: Any):
        """Stage input onto ``self._device`` using zero-copy GPU or pinned H2D copy."""
        torch = self._torch
        if isinstance(value, torch.Tensor):
            if (
                value.device.type == self._device.type
                and (
                    self._device.type != "cuda"
                    or value.device.index in (None, self.device_id)
                )
                and value.dtype == dtype
            ):
                return value.contiguous()
            tensor = value.detach().cpu()
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(value))

        if tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)

        shape = tuple(tensor.shape)
        if self._device.type == "cuda":
            pinned_key = (name, shape, dtype)
            pinned = self._pinned_host_buffers.get(pinned_key)
            if pinned is None:
                pinned = torch.empty(shape, dtype=dtype, pin_memory=True)
                self._pinned_host_buffers[pinned_key] = pinned
            pinned.copy_(tensor)
            dev_buf = self._get_device_buffer(name, shape, dtype)
            dev_buf.copy_(pinned, non_blocking=True)
            return dev_buf

        return tensor.to(device=self._device).contiguous()

    def _sync_io_metadata(self) -> None:
        """Populate input/output tensor names from the loaded TRT engine."""
        trt = self._trt
        if self._uses_v3_api:
            io_names = [
                self.engine.get_tensor_name(i)
                for i in range(self.engine.num_io_tensors)
            ]
            inputs = [
                n
                for n in io_names
                if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
            ]
            outputs = [
                n
                for n in io_names
                if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
            ]
        else:
            inputs = [
                self.engine.get_binding_name(i)
                for i in range(self.engine.num_bindings)
                if self.engine.binding_is_input(i)
            ]
            outputs = [
                self.engine.get_binding_name(i)
                for i in range(self.engine.num_bindings)
                if not self.engine.binding_is_input(i)
            ]

        if inputs:
            self.metadata["input_name"] = inputs[0]
        if outputs and not self.metadata.get("output_names"):
            self.metadata["output_names"] = outputs

    def _trt_dtype_to_torch(self, trt_dtype: Any) -> Any:
        """Convert a TensorRT DataType enum/alias to the matching PyTorch dtype."""
        trt = self._trt
        torch = self._torch
        mapping: dict[Any, Any] = {}

        data_type = getattr(trt, "DataType", None)
        if data_type is not None:
            for attr_name, torch_dt in (
                ("FLOAT", torch.float32),
                ("HALF", torch.float16),
                ("INT32", torch.int32),
                ("INT64", torch.int64),
                ("INT8", torch.int8),
                ("UINT8", torch.uint8),
                ("BOOL", torch.bool),
                ("BF16", torch.bfloat16),
            ):
                if hasattr(data_type, attr_name):
                    mapping[getattr(data_type, attr_name)] = torch_dt

        for attr_name, torch_dt in (
            ("float32", torch.float32),
            ("float16", torch.float16),
            ("int32", torch.int32),
            ("int64", torch.int64),
            ("int8", torch.int8),
            ("uint8", torch.uint8),
            ("bool", torch.bool),
            ("bfloat16", torch.bfloat16),
        ):
            if hasattr(trt, attr_name):
                mapping[getattr(trt, attr_name)] = torch_dt

        return mapping.get(trt_dtype, torch.float32)

    def predict(
        self,
        inputs: np.ndarray,
        *,
        task: str | None = None,
        as_dict: bool = False,
        return_torch: bool = False,
    ) -> tuple[Any, Any]:
        """Execute a batch on GPU via TensorRT and return ``(features_or_None, preds)``."""
        trt = self._trt

        if self._uses_v3_api:
            in_dtype = self._trt_dtype_to_torch(
                self.engine.get_tensor_dtype(self.input_name)
            )
        else:
            in_idx = self.engine.get_binding_index(self.input_name)
            in_dtype = self._trt_dtype_to_torch(self.engine.get_binding_dtype(in_idx))

        stream_handle = int(getattr(self.stream, "cuda_stream", 0))
        output_tensors: dict[str, Any] = {}

        with self._stream_context():
            in_tensor = self._to_device_tensor(self.input_name, inputs, in_dtype)

            if self._uses_v3_api:
                self.context.set_input_shape(self.input_name, tuple(in_tensor.shape))
                self.context.set_tensor_address(
                    self.input_name, int(in_tensor.data_ptr())
                )

                for i in range(self.engine.num_io_tensors):
                    name = self.engine.get_tensor_name(i)
                    if self.engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
                        continue
                    out_shape = tuple(
                        int(d) for d in self.context.get_tensor_shape(name)
                    )
                    out_dtype = self._trt_dtype_to_torch(
                        self.engine.get_tensor_dtype(name)
                    )
                    out_buf = self._get_device_buffer(name, out_shape, out_dtype)
                    self.context.set_tensor_address(name, int(out_buf.data_ptr()))
                    output_tensors[name] = out_buf

                ok = self.context.execute_async_v3(stream_handle)
                if not ok:
                    raise RuntimeError("TensorRT execute_async_v3 returned False.")
            else:
                in_idx = self.engine.get_binding_index(self.input_name)
                self.context.set_binding_shape(in_idx, tuple(in_tensor.shape))
                bindings = [0] * self.engine.num_bindings
                bindings[in_idx] = int(in_tensor.data_ptr())

                for idx in range(self.engine.num_bindings):
                    if self.engine.binding_is_input(idx):
                        continue
                    name = self.engine.get_binding_name(idx)
                    out_shape = tuple(
                        int(d) for d in self.context.get_binding_shape(idx)
                    )
                    out_dtype = self._trt_dtype_to_torch(
                        self.engine.get_binding_dtype(idx)
                    )
                    out_buf = self._get_device_buffer(name, out_shape, out_dtype)
                    bindings[idx] = int(out_buf.data_ptr())
                    output_tensors[name] = out_buf

                if hasattr(self.context, "execute_async_v2"):
                    ok = self.context.execute_async_v2(
                        bindings=bindings, stream_handle=stream_handle
                    )
                else:
                    ok = self.context.execute_v2(bindings=bindings)
                if not ok:
                    raise RuntimeError("TensorRT execute_v2 returned False.")

        self.stream.synchronize()
        if return_torch:
            raw_outputs = {
                name: tensor.clone() for name, tensor in output_tensors.items()
            }
        else:
            raw_outputs = {
                name: tensor.detach().cpu().numpy()
                for name, tensor in output_tensors.items()
            }
        return self._format_outputs(raw_outputs, task=task, as_dict=as_dict)


def load_inference_engine(
    model_path: str | Path,
    *,
    backend: str | None = None,
    **kwargs: Any,
) -> BaseInferenceEngine:
    """Instantiate the appropriate inference engine from file extension or backend.

    Parameters
    ----------
    model_path : str or pathlib.Path
        Path to an ``.onnx``, ``.engine``, or ``.trt`` model file.
    backend : {"onnx", "tensorrt"} or None, optional
        Optional explicit backend override (e.g., ``backend="tensorrt"`` when
        compiling from an ``.onnx`` model).
    **kwargs : dict
        Forwarded to ``ONNXInferenceEngine`` or ``TensorRTInferenceEngine``.
    """
    path = Path(model_path)
    ext = path.suffix.lower()
    if backend is not None:
        backend_norm = backend.lower()
        if backend_norm == "onnx":
            return ONNXInferenceEngine(path, **kwargs)
        if backend_norm in ("tensorrt", "trt"):
            return TensorRTInferenceEngine(path, **kwargs)
        raise ValueError(
            f"Unsupported inference backend '{backend}'; expected 'onnx' or 'tensorrt'."
        )
    if ext == ".onnx":
        return ONNXInferenceEngine(path, **kwargs)
    if ext in (".engine", ".trt"):
        return TensorRTInferenceEngine(path, **kwargs)
    raise ValueError(
        f"Unsupported inference model extension '{ext}' for '{path}'. "
        "Expected '.onnx', '.engine', or '.trt'."
    )
