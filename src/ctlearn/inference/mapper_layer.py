"""PyTorch modules for in-graph camera pixel mapping and ONNX export wrapping."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

__all__ = [
    "VALID_MAPPER_MODES",
    "VALID_TARGET_DEVICES",
    "ImageMapperModule",
    "MappedCTLearnWrapper",
    "MultiTaskCTLearnWrapper",
    "infer_pytorch_task_names",
]

VALID_MAPPER_MODES = ("auto", "gather", "dense", "compressed_dense")
VALID_TARGET_DEVICES = ("auto", "cpu", "cuda", "gpu", "tensorrt", "trt")
_GPU_TARGETS = {"cuda", "gpu", "tensorrt", "trt"}


def infer_pytorch_task_names(
    model: nn.Module,
    ctlearn_config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Infer ordered prediction task names from a CTLearn PyTorch model.

    Parameters
    ----------
    model : torch.nn.Module
        CTLearn PyTorch model instance.
    ctlearn_config : mapping or None, optional
        Optional saved CTLearn checkpoint configuration dictionary.

    Returns
    -------
    list of str
        Ordered list of prediction task names.
    """
    head = getattr(model, "head", None)
    heads_dict = getattr(head, "heads_dict", None)
    if isinstance(heads_dict, Mapping) and heads_dict:
        return list(heads_dict.keys())

    if isinstance(ctlearn_config, Mapping):
        for section in ("TrainCTLearnPyTorchModel", "TrainCTLearnModel"):
            cfg = ctlearn_config.get(section)
            if isinstance(cfg, Mapping) and cfg.get("reco_tasks"):
                return list(cfg["reco_tasks"])

    return ["output"]


def _forward_ctlearn_model(
    model: nn.Module,
    x: torch.Tensor,
    task_names: Sequence[str],
    include_features: bool,
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Execute a PyTorch model and normalize predictions and optional features."""
    result = model(x)
    if isinstance(result, tuple) and len(result) == 2:
        preds, features = result
    else:
        preds, features = result, None

    if isinstance(preds, Mapping):
        missing = [t for t in task_names if t not in preds]
        if missing:
            raise KeyError(
                f"Model output dictionary is missing expected task(s): {missing}. "
                f"Available keys: {list(preds.keys())}."
            )
        pred_tensors = [preds[task] for task in task_names]
    else:
        if len(task_names) != 1:
            raise ValueError(
                f"Model returned a single tensor output, expected 1 task name but got {list(task_names)}."
            )
        pred_tensors = [preds]

    selected_features = (
        features if (include_features and features is not None) else None
    )
    return pred_tensors, selected_features


def _normalize_image_shape(
    image_shape: int | Sequence[int] | None, n_out: int
) -> tuple[int, int]:
    """Resolve and validate ``(height, width)`` output dimensions."""
    if image_shape is None:
        side = round(math.sqrt(n_out))
        if side * side != n_out:
            raise ValueError(
                f"Cannot infer non-square image_shape from n_out={n_out}; "
                "pass image_shape=(height, width) explicitly."
            )
        height, width = side, side
    elif isinstance(image_shape, (int, np.integer)):
        height = width = int(image_shape)
    elif len(image_shape) == 2:
        height, width = int(image_shape[0]), int(image_shape[1])
    else:
        raise ValueError(
            f"image_shape must be an int or a 2-tuple (H, W), got {image_shape}."
        )

    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape dimensions must be positive, got {(height, width)}.")
    if height * width != n_out:
        raise ValueError(
            f"image_shape={(height, width)} implies {height * width} output pixels, "
            f"but mapping_table has {n_out} columns."
        )
    return height, width


def _to_canonical_csc(mapping_table: Any) -> sp.csc_matrix:
    """Convert a sparse matrix, NumPy array, or torch Tensor into clean CSC."""
    if isinstance(mapping_table, torch.Tensor):
        mapping_table = mapping_table.detach().cpu().numpy()

    if sp.issparse(mapping_table):
        if mapping_table.ndim != 2:
            raise TypeError(
                "mapping_table must be a 2D matrix of shape (n_pixels, H * W); "
                f"got ndim={mapping_table.ndim}."
            )
        csc = mapping_table.tocsc(copy=True).astype(np.float32)
    elif isinstance(mapping_table, np.ndarray):
        if mapping_table.ndim != 2:
            raise TypeError(
                "mapping_table must be a 2D matrix of shape (n_pixels, H * W); "
                f"got shape={mapping_table.shape}."
            )
        csc = sp.csc_matrix(mapping_table.astype(np.float32, copy=False))
    else:
        raise TypeError(
            "mapping_table must be a 2D scipy sparse matrix, numpy.ndarray, "
            "torch.Tensor, or ImageMapper instance; "
            f"got {type(mapping_table).__name__}."
        )

    csc.sum_duplicates()
    csc.eliminate_zeros()
    csc.sort_indices()
    return csc


class ImageMapperModule(nn.Module):
    """Exportable in-graph camera pixel mapping module replicating ``ImageMapper``.

    Converts any ``dl1_data_handler`` ``ImageMapper.mapping_table`` matrix of
    shape ``(n_pixels, height * width)`` into an ONNX/TensorRT-exportable
    ``torch.nn.Module`` supporting four execution strategies:

    - ``"gather"``: Compact sparse K-vertex ``Gather`` + ``Mul`` + ``ReduceSum``
      with zero padding-copy overhead (~0.42 MiB for LST-1 BilinearMapper,
      exact numerical parity).
    - ``"dense"``: Full dense ``nn.Linear(n_pixels, H * W, bias=False)`` GEMM
      suited for TensorCore / cuBLAS GPU execution.
    - ``"compressed_dense"``: Dense GEMM restricted to non-zero output columns
      followed by indexed scatter into the full 2D grid.
    - ``"auto"``: Selects ``"gather"`` for CPU/portable sparse mappers and
      ``"dense"`` / ``"compressed_dense"`` when targeting GPU/TensorRT.

    Parameters
    ----------
    mapping_table : scipy.sparse.spmatrix, numpy.ndarray, torch.Tensor, or ImageMapper
        Mapping matrix of shape ``(n_pixels, height * width)``, or a
        ``dl1_data_handler`` ``ImageMapper`` instance exposing ``mapping_table``.
    image_shape : int or tuple of (int, int) or None, optional
        Output spatial dimensions ``(height, width)`` or ``size`` for square
        outputs. Inferred from ``mapping_table`` if ``None``.
    n_channels : int or None, optional
        Optional static input channel count for explicit ONNX reshape dimensions.
    channels_first : bool, default=True
        When ``True``, expects ``(B, C, P)`` and outputs ``(B, C, H, W)``.
        When ``False``, expects ``(B, P, C)`` and outputs ``(B, H, W, C)``.
    mode : {"auto", "gather", "dense", "compressed_dense"}, default="auto"
        Mapping execution strategy.
    target_device : {"auto", "cpu", "cuda", "gpu", "tensorrt", "trt"}, default="auto"
        Target backend hint used when ``mode="auto"``.
    mapper_type : str or None, optional
        Optional human-readable mapper class name for metadata tracking.
    camera_type : str or None, optional
        Optional camera name for metadata tracking.
    """

    def __init__(
        self,
        mapping_table: Any,
        image_shape: int | Sequence[int] | None = None,
        n_channels: int | None = None,
        channels_first: bool = True,
        mode: str = "auto",
        target_device: str = "auto",
        *,
        mapper_type: str | None = None,
        camera_type: str | None = None,
    ) -> None:
        super().__init__()

        if hasattr(mapping_table, "mapping_table"):
            mapper_obj = mapping_table
            table = mapper_obj.mapping_table
            if image_shape is None:
                image_shape = mapper_obj.image_shape
            if mapper_type is None:
                mapper_type = type(mapper_obj).__name__
            if camera_type is None:
                camera_type = getattr(mapper_obj, "camera_type", None)
        else:
            table = mapping_table

        csc = _to_canonical_csc(table)
        n_pixels, n_out = csc.shape
        if n_pixels <= 0 or n_out <= 0:
            raise ValueError(
                f"mapping_table must have positive shape, got {(n_pixels, n_out)}."
            )

        height, width = _normalize_image_shape(image_shape, n_out)

        if n_channels is not None and int(n_channels) <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}.")

        normalized_mode = mode.lower()
        if normalized_mode not in VALID_MAPPER_MODES:
            raise ValueError(
                f"Invalid mode {mode!r}; expected one of {VALID_MAPPER_MODES}."
            )
        normalized_target = target_device.lower()
        if normalized_target not in VALID_TARGET_DEVICES:
            raise ValueError(
                f"Invalid target_device {target_device!r}; "
                f"expected one of {VALID_TARGET_DEVICES}."
            )

        nnz_per_col = np.diff(csc.indptr)
        max_col_nnz = int(nnz_per_col.max()) if nnz_per_col.size > 0 else 0
        n_active_cols = int(np.count_nonzero(nnz_per_col))

        self.n_pixels = int(n_pixels)
        self.height = height
        self.width = width
        self.image_shape = (height, width)
        self.n_out = int(n_out)
        self.n_channels = int(n_channels) if n_channels is not None else None
        self.channels_first = bool(channels_first)
        self.requested_mode = normalized_mode
        self.target_device = normalized_target
        self.mapper_type = mapper_type
        self.camera_type = camera_type
        self.nnz = int(csc.nnz)
        self.max_col_nnz = max_col_nnz
        self.n_active_cols = n_active_cols
        self.k_max = max(1, max_col_nnz)
        self.resolved_mode = self._resolve_mode()

        self.linear: nn.Linear | None = None
        self.register_buffer("indices", None)
        self.register_buffer("weights", None)
        self.register_buffer("col_map", None)

        if self.resolved_mode == "dense":
            self._init_dense(csc)
        elif self.resolved_mode == "compressed_dense":
            self._init_compressed_dense(csc, nnz_per_col)
        else:
            self._init_gather(csc)

    def _resolve_mode(self) -> str:
        """Select concrete implementation mode based on sparsity and target device."""
        if self.requested_mode != "auto":
            return self.requested_mode

        active_ratio = self.n_active_cols / max(self.n_out, 1)
        dense_bytes = self.n_pixels * self.n_out * 4

        if self.target_device in _GPU_TARGETS:
            if 0 < active_ratio < 0.4 and dense_bytes > 32 * 1024 * 1024:
                return "compressed_dense"
            return "dense"

        # Portable / CPU default: prefer compact exact sparse gather for interpolation mappers.
        if self.max_col_nnz <= 12:
            return "gather"
        if 0 < active_ratio < 0.75:
            return "compressed_dense"
        return "dense"

    def _init_gather(self, csc: sp.csc_matrix) -> None:
        """Initialize sparse K-vertex gather indices and weights (pad slot -> idx 0, weight 0)."""
        indices = np.zeros((self.n_out, self.k_max), dtype=np.int64)
        weights = np.zeros((self.n_out, self.k_max), dtype=np.float32)

        for col in range(self.n_out):
            start, end = int(csc.indptr[col]), int(csc.indptr[col + 1])
            k = end - start
            if k > 0:
                indices[col, :k] = csc.indices[start:end]
                weights[col, :k] = csc.data[start:end]

        self.indices = torch.from_numpy(np.ascontiguousarray(indices.reshape(-1)))
        self.weights = torch.from_numpy(np.ascontiguousarray(weights))

    def _init_dense(self, csc: sp.csc_matrix) -> None:
        """Initialize full dense GEMM linear projection."""
        dense = csc.toarray().astype(np.float32)
        linear = nn.Linear(self.n_pixels, self.n_out, bias=False)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(np.ascontiguousarray(dense.T)))
        self.linear = linear

    def _init_compressed_dense(
        self, csc: sp.csc_matrix, nnz_per_col: np.ndarray
    ) -> None:
        """Initialize active-column GEMM followed by zero-padded index expansion."""
        active_cols = np.flatnonzero(nnz_per_col > 0)
        n_active = len(active_cols)
        if n_active == self.n_out:
            self._init_dense(csc)
            return
        if n_active == 0:
            self.linear = None
            return

        active_dense = csc[:, active_cols].toarray().astype(np.float32)
        linear = nn.Linear(self.n_pixels, n_active, bias=False)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(np.ascontiguousarray(active_dense.T)))
        self.linear = linear

        col_map = np.full(self.n_out, n_active, dtype=np.int64)
        col_map[active_cols] = np.arange(n_active, dtype=np.int64)
        self.col_map = torch.from_numpy(col_map)

    @classmethod
    def from_image_mapper(
        cls,
        image_mapper: Any,
        n_channels: int | None = None,
        channels_first: bool = True,
        mode: str = "auto",
        target_device: str = "auto",
    ) -> ImageMapperModule:
        """Build an ``ImageMapperModule`` from a ``dl1_data_handler`` ``ImageMapper``."""
        if getattr(image_mapper, "mapping_table", None) is None:
            raise ValueError(
                f"Mapper {type(image_mapper).__name__!r} does not define mapping_table."
            )
        return cls(
            image_mapper,
            n_channels=n_channels,
            channels_first=channels_first,
            mode=mode,
            target_device=target_device,
        )

    @classmethod
    def from_mapper(
        cls,
        image_mapper: Any,
        n_channels: int | None = None,
        channels_first: bool = True,
        mode: str = "auto",
        target_device: str = "auto",
    ) -> ImageMapperModule:
        """Alias for :meth:`from_image_mapper`."""
        return cls.from_image_mapper(
            image_mapper=image_mapper,
            n_channels=n_channels,
            channels_first=channels_first,
            mode=mode,
            target_device=target_device,
        )

    @classmethod
    def from_camera_geometry(
        cls,
        geometry: Any,
        mapper_type: str = "BilinearMapper",
        subarray: Any = None,
        mapper_config: Any = None,
        n_channels: int | None = None,
        channels_first: bool = True,
        mode: str = "auto",
        target_device: str = "auto",
    ) -> ImageMapperModule:
        """Build a ``dl1_data_handler`` mapper from ``geometry`` without mutating it."""
        from dl1_data_handler.core.mapper.image import ImageMapper

        # ImageMapper rotates CameraGeometry in-place during initialization.
        geom_copy = copy.deepcopy(geometry)
        kwargs: dict[str, Any] = {"geometry": geom_copy}
        if subarray is not None:
            kwargs["subarray"] = subarray
        if mapper_config is not None:
            kwargs["config"] = mapper_config
        image_mapper = ImageMapper.from_name(mapper_type, **kwargs)
        return cls.from_image_mapper(
            image_mapper=image_mapper,
            n_channels=n_channels,
            channels_first=channels_first,
            mode=mode,
            target_device=target_device,
        )

    @property
    def indices_2d(self) -> torch.Tensor | None:
        """Return gather indices reshaped to ``(height * width, k_max)`` when in gather mode."""
        if self.indices is None:
            return None
        return self.indices.view(self.n_out, self.k_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw pixel channels ``(B, C, P)`` (or ``(B, P, C)``) to 2D images."""
        if not self.channels_first:
            x = x.transpose(1, 2)

        batch_size = x.shape[0]
        n_channels = x.shape[1]

        if self.resolved_mode == "gather":
            if self.max_col_nnz == 0:
                if self.n_channels is not None:
                    out = x.new_zeros(
                        (batch_size, self.n_channels, self.height, self.width)
                    )
                else:
                    out = x.new_zeros(
                        (batch_size, n_channels, self.height, self.width)
                    )
            else:
                gathered = torch.index_select(x, 2, self.indices)
                if self.k_max == 1:
                    mapped = gathered * self.weights.reshape(-1)
                else:
                    gathered = gathered.reshape(
                        batch_size, n_channels, self.n_out, self.k_max
                    )
                    mapped = (gathered * self.weights).sum(dim=-1)
                if self.n_channels is not None:
                    out = mapped.reshape(
                        batch_size, self.n_channels, self.height, self.width
                    )
                else:
                    out = mapped.reshape(
                        batch_size, n_channels, self.height, self.width
                    )
        else:
            x_flat = x.reshape(-1, self.n_pixels)
            if self.resolved_mode == "dense":
                y = self.linear(x_flat)
            elif self.linear is None:
                y = x_flat.new_zeros((x_flat.shape[0], self.n_out))
            elif self.col_map is None:
                y = self.linear(x_flat)
            else:
                y_active = self.linear(x_flat)
                zero_col = y_active[:, :1] * 0.0
                y_pad = torch.cat((y_active, zero_col), dim=1)
                y = torch.index_select(y_pad, 1, self.col_map)

            if self.n_channels is not None:
                out = y.reshape(-1, self.n_channels, self.height, self.width)
            else:
                out = y.reshape(batch_size, n_channels, self.height, self.width)

        if not self.channels_first:
            out = out.permute(0, 2, 3, 1)
        return out

    def stats(self) -> dict[str, Any]:
        """Return parameter, memory footprint, and FLOP statistics for this mapper."""
        if self.resolved_mode == "dense":
            weight_elems = self.n_pixels * self.n_out
            index_bytes = 0
            flops_per_channel = 2 * self.n_pixels * self.n_out
        elif self.resolved_mode == "compressed_dense":
            weight_elems = self.n_pixels * self.n_active_cols
            index_bytes = self.n_out * 8 if self.col_map is not None else 0
            flops_per_channel = 2 * self.n_pixels * self.n_active_cols
        else:
            weight_elems = self.k_max * self.n_out
            index_bytes = self.k_max * self.n_out * 8
            flops_per_channel = 2 * self.k_max * self.n_out

        return {
            "requested_mode": self.requested_mode,
            "resolved_mode": self.resolved_mode,
            "mapper_type": self.mapper_type,
            "camera_type": self.camera_type,
            "n_pixels": self.n_pixels,
            "image_shape": (self.height, self.width),
            "n_active_pixels": self.n_active_cols,
            "nnz": self.nnz,
            "max_col_nnz": self.max_col_nnz,
            "weight_bytes_fp32": int(weight_elems * 4 + index_bytes),
            "weight_bytes_fp16": int(weight_elems * 2 + index_bytes),
            "flops_per_channel": int(flops_per_channel),
            "h2d_payload_ratio": float(self.n_out / max(self.n_pixels, 1)),
        }

    def extra_repr(self) -> str:
        return (
            f"n_pixels={self.n_pixels}, image_shape=({self.height}, "
            f"{self.width}), n_channels={self.n_channels}, "
            f"channels_first={self.channels_first}, mode={self.resolved_mode!r}"
        )


class MappedCTLearnWrapper(nn.Module):
    """Export wrapper combining optional ``ImageMapperModule`` and a CTLearn model.

    Parameters
    ----------
    mapper_module : ImageMapperModule or None
        Optional in-graph pixel mapper. If provided, ``forward`` expects raw
        ``(B, C, P)`` tensors; otherwise it expects mapped ``(B, C, H, W)`` tensors.
    base_model : torch.nn.Module
        CTLearn PyTorch model returning ``(preds, features)`` or a tensor/dict.
    task_names : sequence of str or None, optional
        Ordered prediction task names. Inferred from ``base_model`` if ``None``.
    include_features : bool, optional
        Whether to append backbone feature vectors to exported outputs.
    """

    def __init__(
        self,
        mapper_module: ImageMapperModule | None,
        base_model: nn.Module,
        task_names: Sequence[str] | None = None,
        include_features: bool = False,
    ) -> None:
        super().__init__()
        self.mapper = mapper_module
        self.base_model = base_model
        self.task_names = (
            list(task_names)
            if task_names is not None
            else infer_pytorch_task_names(base_model)
        )
        self.include_features = bool(include_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run optional mapping and model inference, returning positional tensors."""
        if self.mapper is not None:
            x = self.mapper(x)
        pred_tensors, features = _forward_ctlearn_model(
            self.base_model, x, self.task_names, self.include_features
        )
        if features is not None and features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        outputs = list(pred_tensors)
        if features is not None:
            outputs.append(features)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


class MultiTaskCTLearnWrapper(nn.Module):
    """Combine multiple task models sharing one input (and optional shared mapper).

    Parameters
    ----------
    models_by_task : mapping of str to torch.nn.Module
        Ordered mapping from task name (e.g., ``"type"``, ``"energy"``,
        ``"cameradirection"``) to PyTorch model.
    mapper_module : ImageMapperModule or None, optional
        Optional shared in-graph mapper run once before all task models.
    include_features : bool, optional
        Whether to include backbone feature vectors for each unique model.
    """

    def __init__(
        self,
        models_by_task: Mapping[str, nn.Module],
        mapper_module: ImageMapperModule | None = None,
        include_features: bool = False,
    ) -> None:
        super().__init__()
        if not models_by_task:
            raise ValueError("models_by_task must contain at least one task model.")

        self.mapper = mapper_module
        self.task_names = list(models_by_task.keys())
        self.include_features = bool(include_features)

        # Sanitize 'type' key because nn.Module reserves '.type()'.
        self._task_mapping = {
            task: f"task_{task}" if hasattr(nn.Module, task) else task
            for task in self.task_names
        }
        self.models = nn.ModuleDict(
            {self._task_mapping[t]: m for t, m in models_by_task.items()}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run shared optional mapping once followed by all task models."""
        if self.mapper is not None:
            x = self.mapper(x)

        pred_outputs: list[torch.Tensor] = []
        feature_outputs: list[torch.Tensor] = []
        cached_results: dict[int, tuple[Any, torch.Tensor | None]] = {}
        emitted_feature_ids: set[int] = set()

        for task in self.task_names:
            model = self.models[self._task_mapping[task]]
            model_id = id(model)
            if model_id not in cached_results:
                raw_out = model(x)
                if isinstance(raw_out, tuple) and len(raw_out) == 2:
                    cached_results[model_id] = raw_out
                else:
                    cached_results[model_id] = (raw_out, None)

            preds, features = cached_results[model_id]
            if isinstance(preds, Mapping):
                if task in preds:
                    pred_outputs.append(preds[task])
                elif len(preds) == 1:
                    pred_outputs.append(next(iter(preds.values())))
                else:
                    raise KeyError(
                        f"Task '{task}' not found in model outputs {list(preds.keys())}."
                    )
            else:
                pred_outputs.append(preds)

            if (
                self.include_features
                and features is not None
                and model_id not in emitted_feature_ids
            ):
                if features.ndim > 2:
                    features = torch.flatten(features, start_dim=1)
                feature_outputs.append(features)
                emitted_feature_ids.add(model_id)

        outputs = pred_outputs + feature_outputs
        return outputs[0] if len(outputs) == 1 else tuple(outputs)
