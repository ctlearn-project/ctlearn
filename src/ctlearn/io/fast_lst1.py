"""Fast vectorized I/O and preprocessing helpers for LST-1 DL1 prediction."""

__all__ = [
    "SUPPORTED_CHANNELS",
    "FastImageMapper",
    "get_unmapped_images_batch",
    "iter_lst1_macro_blocks",
    "iter_lst1_single_pass_blocks",
    "required_image_columns",
    "resolve_matching_row_indices",
]

import contextlib
import importlib
import logging
import os
import queue
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import tables

_logger = logging.getLogger(__name__)

try:
    import numba as nb
except ImportError:  # pragma: no cover - optional acceleration fallback
    nb = None

SUPPORTED_CHANNELS = (
    "image",
    "log_image",
    "cleaned_image",
    "log_cleaned_image",
    "peak_time",
    "relative_peak_time",
    "cleaned_peak_time",
    "cleaned_relative_peak_time",
)
_SUPPORTED_CHANNEL_SET = frozenset(SUPPORTED_CHANNELS)


def _select_numba_threading_layer() -> str:
    """Prefer OpenMP when Numba's OpenMP backend is available, else workqueue."""
    try:
        importlib.import_module("numba.np.ufunc.omppool")
    except (ImportError, OSError):
        return "workqueue"
    return "omp"


if nb is not None:
    if "NUMBA_THREADING_LAYER" not in os.environ:
        # Avoid TBB version warnings while falling back to workqueue on macOS without OpenMP.
        nb.config.THREADING_LAYER = _select_numba_threading_layer()
    if "NUMBA_NUM_THREADS" not in os.environ and "OMP_NUM_THREADS" in os.environ:
        try:
            _omp_threads = int(os.environ["OMP_NUM_THREADS"])
        except ValueError:
            _omp_threads = 0
        if _omp_threads > 0:
            nb.set_num_threads(min(_omp_threads, nb.get_num_threads()))


def _safe_njit(fn):
    """Compile a Numba kernel with on-disk caching, falling back gracefully."""
    if nb is None:
        return None
    try:
        return nb.njit(parallel=True, cache=True)(fn)
    except (RuntimeError, OSError, TypeError):  # pragma: no cover - uncacheable env
        try:
            return nb.njit(parallel=True, cache=False)(fn)
        except (RuntimeError, OSError, TypeError):
            return None


def _ncp_to_nchw_csr_impl(
    raw_flat: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    out_flat: np.ndarray,
) -> None:
    """Gather CSR-mapped pixels directly into C-contiguous ``(N*C, H*W)`` output."""
    n_samples = raw_flat.shape[0]
    n_out = out_flat.shape[1]
    for m in nb.prange(n_samples):
        row_in = raw_flat[m]
        row_out = out_flat[m]
        for j in range(n_out):
            acc = np.float32(0.0)
            start = indptr[j]
            end = indptr[j + 1]
            for k in range(start, end):
                acc += data[k] * row_in[indices[k]]
            row_out[j] = acc


def _ncp_to_nhwc_csr_impl(
    raw_ncp: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    out_nhwc_flat: np.ndarray,
) -> None:
    """Gather CSR-mapped pixels from ``(N, C, P)`` directly into ``(N, H*W, C)``."""
    n_events = raw_ncp.shape[0]
    n_channels = raw_ncp.shape[1]
    n_out = out_nhwc_flat.shape[1]
    for b in nb.prange(n_events):
        ev_in = raw_ncp[b]
        ev_out = out_nhwc_flat[b]
        for j in range(n_out):
            start = indptr[j]
            end = indptr[j + 1]
            for c in range(n_channels):
                acc = np.float32(0.0)
                chan_in = ev_in[c]
                for k in range(start, end):
                    acc += data[k] * chan_in[indices[k]]
                ev_out[j, c] = acc


_map_ncp_to_nchw_csr = _safe_njit(_ncp_to_nchw_csr_impl)
_map_ncp_to_nhwc_csr = _safe_njit(_ncp_to_nhwc_csr_impl)


def required_image_columns(channels: Sequence[str]) -> tuple[str, ...]:
    """Return the minimal LST-1 DL1 image table columns needed for ``channels``.

    Parameters
    ----------
    channels : sequence of str
        Configured channel names (for example ``cleaned_image`` and
        ``cleaned_relative_peak_time``).

    Returns
    -------
    tuple of str
        Ordered tuple subset of ``('image', 'peak_time', 'image_mask')``.
    """
    lowered = [ch.lower() for ch in channels]
    cols = []
    if any("image" in ch for ch in lowered):
        cols.append("image")
    if any("peak_time" in ch for ch in lowered):
        cols.append("peak_time")
    if any("cleaned" in ch for ch in lowered):
        cols.append("image_mask")
    return tuple(cols)


def resolve_matching_row_indices(
    image_event_ids: np.ndarray,
    valid_event_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve matching row indices between the image and filtered parameter tables.

    Uses vectorized ``np.searchsorted`` (supporting both sorted and unsorted
    event IDs as well as duplicate event IDs) and orders surviving pairs by
    ascending image-table row index for sequential HDF5 reads.

    Parameters
    ----------
    image_event_ids : np.ndarray
        1D array of ``event_id`` values from the DL1 image table.
    valid_event_ids : np.ndarray
        1D array of ``event_id`` values surviving pre-filtering on the parameter table.

    Returns
    -------
    img_rows : np.ndarray
        1D ``int64`` array of matching row indices into the DL1 image table,
        sorted ascending.
    param_rows : np.ndarray
        1D ``int64`` array of corresponding indices into ``valid_event_ids``.
    """
    img_eids = np.asarray(image_event_ids)
    val_eids = np.asarray(valid_event_ids)
    n_img = len(img_eids)
    n_val = len(val_eids)
    if n_img == 0 or n_val == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    is_img_sorted = bool(n_img <= 1 or np.all(img_eids[:-1] <= img_eids[1:]))
    if is_img_sorted:
        sorted_img = img_eids
        img_order = None
    else:
        img_order = np.argsort(img_eids, kind="mergesort")
        sorted_img = img_eids[img_order]

    has_dup_img = bool(n_img > 1 and np.any(sorted_img[:-1] == sorted_img[1:]))
    if not has_dup_img:
        pos = np.searchsorted(sorted_img, val_eids, side="left")
        pos_safe = np.minimum(pos, n_img - 1)
        matched = (pos < n_img) & (sorted_img[pos_safe] == val_eids)
        matched_pos = pos[matched]
        img_rows = matched_pos if img_order is None else img_order[matched_pos]
        param_rows = np.flatnonzero(matched)
    else:
        left = np.searchsorted(sorted_img, val_eids, side="left")
        right = np.searchsorted(sorted_img, val_eids, side="right")
        counts = right - left
        matched = counts > 0
        if not np.any(matched):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        l_m = left[matched]
        c_m = counts[matched]
        p_m = np.flatnonzero(matched)
        total = int(c_m.sum())
        starts = np.cumsum(c_m) - c_m
        offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, c_m)
        matched_pos = np.repeat(l_m, c_m) + offsets
        img_rows = matched_pos if img_order is None else img_order[matched_pos]
        param_rows = np.repeat(p_m, c_m)

    img_rows = np.asarray(img_rows, dtype=np.int64)
    param_rows = np.asarray(param_rows, dtype=np.int64)
    if len(img_rows) > 1 and not np.all(img_rows[:-1] <= img_rows[1:]):
        io_order = np.argsort(img_rows, kind="mergesort")
        img_rows = img_rows[io_order]
        param_rows = param_rows[io_order]
    return img_rows, param_rows


def _prepare_sorted_valid_lookup(
    valid_event_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Pre-index surviving parameter event IDs once for O(log N) chunk matching."""
    val_eids = np.asarray(valid_event_ids)
    n_val = len(val_eids)
    if n_val == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, False
    if n_val <= 1 or bool(np.all(val_eids[:-1] <= val_eids[1:])):
        val_order = np.arange(n_val, dtype=np.int64)
        sorted_val = val_eids
    else:
        val_order = np.argsort(val_eids, kind="mergesort")
        sorted_val = val_eids[val_order]
    has_dup_val = bool(n_val > 1 and np.any(sorted_val[:-1] == sorted_val[1:]))
    return sorted_val, val_order, has_dup_val


def _match_chunk_against_valid(
    chunk_eids: np.ndarray,
    sorted_val: np.ndarray,
    val_order: np.ndarray,
    has_dup_val: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Match a chunk's ``event_id`` array against pre-sorted surviving parameter IDs."""
    n_val = len(sorted_val)
    n_chunk = len(chunk_eids)
    if n_val == 0 or n_chunk == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if not has_dup_val:
        pos = np.searchsorted(sorted_val, chunk_eids, side="left")
        pos_safe = np.minimum(pos, n_val - 1)
        matched = (pos < n_val) & (sorted_val[pos_safe] == chunk_eids)
        local_idx = np.flatnonzero(matched)
        param_idx = val_order[pos[matched]]
        return local_idx, param_idx

    left = np.searchsorted(sorted_val, chunk_eids, side="left")
    right = np.searchsorted(sorted_val, chunk_eids, side="right")
    counts = right - left
    matched = counts > 0
    if not np.any(matched):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    l_m = left[matched]
    c_m = counts[matched]
    c_local = np.flatnonzero(matched)
    total = int(c_m.sum())
    starts = np.cumsum(c_m) - c_m
    offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, c_m)
    matched_pos = np.repeat(l_m, c_m) + offsets
    return np.repeat(c_local, c_m), val_order[matched_pos]


def get_unmapped_images_batch(
    images: np.ndarray | None,
    image_masks: np.ndarray | None,
    peak_times: np.ndarray | None,
    channels: Sequence[str],
    transforms: dict[str, float | int] | None = None,
    *,
    channels_first: bool = False,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized batch equivalent of ``dl1_data_handler`` ``get_unmapped_image``.

    Parameters
    ----------
    images : np.ndarray or None
        Integrated charges of shape ``(N, n_pixels)``. Required if any channel
        contains ``'image'``.
    image_masks : np.ndarray or None
        Boolean cleaning masks of shape ``(N, n_pixels)``. Required if any
        channel contains ``'cleaned'``.
    peak_times : np.ndarray or None
        Peak arrival times of shape ``(N, n_pixels)``. Required if any channel
        contains ``'peak_time'``.
    channels : sequence of str
        Channels to compute (e.g., ``['cleaned_image', 'cleaned_relative_peak_time']``).
    transforms : dict or None, optional
        Compression scale/offset mapping containing ``image_scale``,
        ``image_offset``, ``peak_time_scale``, and ``peak_time_offset``.
    channels_first : bool, default=False
        If ``True``, return layout ``(N, n_channels, n_pixels)`` so each channel
        slice is contiguous and directly feeds NCHW mapping. If ``False``,
        return ``(N, n_pixels, n_channels)``.
    out : np.ndarray or None, optional
        Optional pre-allocated ``float32`` output buffer matching the target shape.

    Returns
    -------
    np.ndarray
        Unmapped image batch of ``float32`` values.
    """
    channel_list = list(channels)
    for channel in channel_list:
        if channel.lower() not in _SUPPORTED_CHANNEL_SET:
            raise ValueError(
                f"Unsupported channel {channel!r}. Expected one of {SUPPORTED_CHANNELS}."
            )

    ref_arr = next(
        (arr for arr in (images, peak_times, image_masks) if arr is not None),
        None,
    )
    if ref_arr is None:
        raise ValueError("At least one input array must be provided.")
    ref_np = np.asarray(ref_arr)
    if ref_np.ndim != 2:
        raise ValueError(
            f"Expected 2D (n_events, n_pixels) inputs, got shape {ref_np.shape}."
        )
    n_events, n_pixels = ref_np.shape
    n_channels = len(channel_list)
    target_shape = (
        (n_events, n_channels, n_pixels)
        if channels_first
        else (n_events, n_pixels, n_channels)
    )
    if out is None:
        out = np.zeros(target_shape, dtype=np.float32)
    else:
        if out.shape != target_shape or out.dtype != np.float32:
            raise ValueError(
                f"Expected pre-allocated output shape {target_shape} (float32), "
                f"got {out.shape} ({out.dtype})."
            )
    if n_events == 0 or n_channels == 0:
        return out

    for name, arr in (
        ("images", images),
        ("image_masks", image_masks),
        ("peak_times", peak_times),
    ):
        if arr is not None and np.asarray(arr).shape != (n_events, n_pixels):
            raise ValueError(
                f"{name} shape {np.asarray(arr).shape} does not match "
                f"{(n_events, n_pixels)}."
            )

    transforms = transforms or {}
    image_scale = float(transforms.get("image_scale", 0.0))
    image_offset = float(transforms.get("image_offset", 0))
    peak_time_scale = float(transforms.get("peak_time_scale", 0.0))
    peak_time_offset = float(transforms.get("peak_time_offset", 0))

    for i, channel in enumerate(channel_list):
        ch = channel.lower()
        chan_view = out[:, i, :] if channels_first else out[:, :, i]

        if "image" in ch:
            if images is None:
                raise ValueError(f"Channel '{channel}' requires the 'images' array.")
            has_transform = image_scale > 0.0 or image_offset > 0
            if "cleaned" in ch and not has_transform:
                if image_masks is None:
                    raise ValueError(
                        f"Channel '{channel}' requires the 'image_masks' array."
                    )
                np.multiply(images, image_masks, out=chan_view, dtype=np.float32)
            else:
                np.copyto(chan_view, images, casting="unsafe")
                if image_scale > 0.0:
                    chan_view /= image_scale
                if image_offset > 0:
                    chan_view -= image_offset
                if "cleaned" in ch:
                    if image_masks is None:
                        raise ValueError(
                            f"Channel '{channel}' requires the 'image_masks' array."
                        )
                    chan_view *= image_masks
        elif "peak_time" in ch:
            if peak_times is None:
                raise ValueError(
                    f"Channel '{channel}' requires the 'peak_times' array."
                )
            if "relative" in ch:
                if "cleaned" in ch:
                    if image_masks is None:
                        raise ValueError(
                            f"Channel '{channel}' requires the 'image_masks' array."
                        )
                    np.multiply(
                        peak_times, image_masks, out=chan_view, dtype=np.float32
                    )
                else:
                    np.copyto(chan_view, peak_times, casting="unsafe")
                counts = np.count_nonzero(chan_view, axis=1)
                if peak_times.dtype == np.float32:
                    sums = chan_view.sum(axis=1, dtype=np.float32)
                    means = np.full(n_events, np.nan, dtype=np.float32)
                    nz = counts > 0
                    means[nz] = sums[nz] / counts[nz]
                    chan_view -= means[:, None]
                else:
                    # Preserve float64 mean precision for integer-encoded peak times.
                    pt_vals = (
                        peak_times * image_masks
                        if "cleaned" in ch
                        else np.asarray(peak_times)
                    )
                    sums = pt_vals.sum(axis=1, dtype=np.float64)
                    means = np.full(n_events, np.nan, dtype=np.float64)
                    nz = counts > 0
                    means[nz] = sums[nz] / counts[nz]
                    chan_view[:] = (
                        np.asarray(peak_times, dtype=np.float64) - means[:, None]
                    ).astype(np.float32)
            else:
                np.copyto(chan_view, peak_times, casting="unsafe")

            if peak_time_scale > 0.0:
                chan_view /= peak_time_scale
            if peak_time_offset > 0:
                chan_view -= peak_time_offset

            if "cleaned" in ch:
                if image_masks is None:
                    raise ValueError(
                        f"Channel '{channel}' requires the 'image_masks' array."
                    )
                chan_view *= image_masks

        if "log" in ch:
            valid = chan_view > 0
            chan_view[valid] = np.log10(chan_view[valid])

    return out


class FastImageMapper:
    """Fast Numba-backed sparse image mapper for contiguous NCHW or NHWC batches.

    Extracts the CSR sparse projection matrix from a ``dl1_data_handler``
    ``ImageMapper`` and performs zero-transpose-copy sparse gathers directly into
    C-contiguous ``(N, C, H, W)`` (PyTorch) or ``(N, H, W, C)`` (Keras) output
    arrays. Falls back cleanly to SciPy CSR matrix multiplication when Numba is
    unavailable or cannot compile, and to ``image_mapper.map_image`` if
    ``mapping_table`` is unavailable.
    """

    def __init__(self, image_mapper: Any) -> None:
        self.image_mapper = image_mapper
        self.image_shape = int(image_mapper.image_shape)
        mapping_table = getattr(image_mapper, "mapping_table", None)
        if mapping_table is not None:
            mt_csr = mapping_table.T.tocsr().astype(np.float32, copy=False)
            self._mt_csr = mt_csr
            self._indptr = np.ascontiguousarray(mt_csr.indptr, dtype=np.int32)
            self._indices = np.ascontiguousarray(mt_csr.indices, dtype=np.int32)
            self._data = np.ascontiguousarray(mt_csr.data, dtype=np.float32)
            self._has_csr = True
        else:
            self._mt_csr = None
            self._indptr = None
            self._indices = None
            self._data = None
            self._has_csr = False

    def _map_with_scipy_csr(
        self,
        raw_ncp: np.ndarray,
        out: np.ndarray,
        output_channels_first: bool,
    ) -> np.ndarray:
        """SciPy/NumPy CSR fallback when Numba acceleration is unavailable."""
        assert self._mt_csr is not None
        n_events, n_channels, n_pixels = raw_ncp.shape
        hw = self.image_shape * self.image_shape
        mapped_nc_hw = self._mt_csr.dot(
            raw_ncp.reshape(n_events * n_channels, n_pixels).T
        ).T
        if output_channels_first:
            np.copyto(out.reshape(n_events * n_channels, hw), mapped_nc_hw)
        else:
            mapped_nhwc = mapped_nc_hw.reshape(n_events, n_channels, hw).transpose(
                0, 2, 1
            )
            np.copyto(out.reshape(n_events, hw, n_channels), mapped_nhwc)
        return out

    def map_batch(
        self,
        raw_images: np.ndarray,
        *,
        input_channels_first: bool = False,
        output_channels_first: bool = False,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map a batch of unmapped pixel vectors onto the 2D camera grid.

        Parameters
        ----------
        raw_images : np.ndarray
            Unmapped batch of shape ``(N, C, P)`` when ``input_channels_first=True``
            or ``(N, P, C)`` when ``input_channels_first=False``.
        input_channels_first : bool, default=False
            Whether ``raw_images`` has layout ``(N, C, P)``.
        output_channels_first : bool, default=False
            If ``True``, return C-contiguous ``(N, C, H, W)`` (PyTorch NCHW).
            If ``False``, return C-contiguous ``(N, H, W, C)`` (Keras NHWC).
        out : np.ndarray or None, optional
            Optional pre-allocated C-contiguous ``float32`` buffer matching the
            output shape.

        Returns
        -------
        np.ndarray
            C-contiguous mapped image batch in the requested layout.
        """
        if raw_images.ndim != 3:
            raise ValueError(f"Expected 3D batch array, got shape {raw_images.shape}.")
        if input_channels_first:
            n_events, n_channels, n_pixels = raw_images.shape
        else:
            n_events, n_pixels, n_channels = raw_images.shape

        h = self.image_shape
        out_shape = (
            (n_events, n_channels, h, h)
            if output_channels_first
            else (n_events, h, h, n_channels)
        )
        if out is not None and (
            out.shape != out_shape
            or out.dtype != np.float32
            or not out.flags["C_CONTIGUOUS"]
        ):
            raise ValueError(
                f"Expected C-contiguous float32 output of shape {out_shape}, "
                f"got shape={out.shape}, dtype={out.dtype}, "
                f"c_contiguous={out.flags['C_CONTIGUOUS']}."
            )

        if n_events == 0 or n_channels == 0:
            return np.empty(out_shape, dtype=np.float32) if out is None else out

        if not self._has_csr:
            raw_npc = (
                np.ascontiguousarray(raw_images.transpose(0, 2, 1), dtype=np.float32)
                if input_channels_first
                else np.ascontiguousarray(raw_images, dtype=np.float32)
            )
            mapped = self.image_mapper.map_image(raw_npc)
            result = (
                np.ascontiguousarray(mapped.transpose(0, 3, 1, 2), dtype=np.float32)
                if output_channels_first
                else np.ascontiguousarray(mapped, dtype=np.float32)
            )
            if out is not None:
                np.copyto(out, result)
                return out
            return result

        raw_ncp = (
            np.ascontiguousarray(raw_images, dtype=np.float32)
            if input_channels_first
            else np.ascontiguousarray(raw_images.transpose(0, 2, 1), dtype=np.float32)
        )
        if out is None:
            out = np.empty(out_shape, dtype=np.float32)

        hw = h * h
        if output_channels_first and _map_ncp_to_nchw_csr is not None:
            try:
                _map_ncp_to_nchw_csr(
                    raw_ncp.reshape(n_events * n_channels, n_pixels),
                    self._indptr,
                    self._indices,
                    self._data,
                    out.reshape(n_events * n_channels, hw),
                )
                return out
            except (RuntimeError, OSError) as exc:  # pragma: no cover
                _logger.warning(
                    "Numba NCHW CSR kernel failed (%s); falling back to SciPy CSR.",
                    exc,
                )
        elif not output_channels_first and _map_ncp_to_nhwc_csr is not None:
            try:
                _map_ncp_to_nhwc_csr(
                    raw_ncp,
                    self._indptr,
                    self._indices,
                    self._data,
                    out.reshape(n_events, hw, n_channels),
                )
                return out
            except (RuntimeError, OSError) as exc:  # pragma: no cover
                _logger.warning(
                    "Numba NHWC CSR kernel failed (%s); falling back to SciPy CSR.",
                    exc,
                )

        return self._map_with_scipy_csr(raw_ncp, out, output_channels_first)


def _read_table_rows(
    table: tables.Table,
    rows: np.ndarray,
    columns: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Read only the requested ``columns`` for ``rows`` with minimal decompression."""
    if not columns:
        return {}
    if len(columns) == 1:
        col = columns[0]
        return {col: table.read_coordinates(rows, field=col)}
    chunk = table.read_coordinates(rows)
    return {col: chunk[col] for col in columns}


def _stream_with_prefetch(
    producer_fn: Any,
    thread_name: str,
) -> Iterator[Any]:
    """Run ``producer_fn(put_item, stop_event)`` in a background thread."""
    q: queue.Queue[Any] = queue.Queue(maxsize=2)
    stop_event = threading.Event()

    def _put_item(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _runner() -> None:
        try:
            producer_fn(_put_item, stop_event)
            _put_item((None, None))
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - surfaced to consumer
            _put_item((None, exc))

    worker = threading.Thread(target=_runner, name=thread_name, daemon=True)
    worker.start()
    try:
        while True:
            item = q.get()
            if item[0] is None:
                err = item[1]
                if err is not None:
                    raise err
                break
            yield item
    finally:
        stop_event.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=5.0)


def iter_lst1_macro_blocks(
    input_url: Any,
    image_table_path: str,
    row_indices: np.ndarray,
    columns: Sequence[str],
    *,
    io_chunk_size: int = 4096,
    prefetch: bool = True,
    h5_file: tables.File | None = None,
) -> Iterator[tuple[int, int, dict[str, np.ndarray]]]:
    """Stream macro-blocks of known ``row_indices`` from an LST-1 HDF5 image table.

    Parameters
    ----------
    input_url : str or pathlib.Path
        Path to the input DL1 HDF5 file.
    image_table_path : str
        HDF5 node path of the image table.
    row_indices : np.ndarray
        1D ``int64`` array of row indices to read (ideally sorted ascending).
    columns : sequence of str
        Image-table columns to return in each yielded dictionary.
    io_chunk_size : int, default=4096
        Number of surviving rows per macro-block read.
    prefetch : bool, default=True
        If ``True`` and multiple macro-blocks exist, read ahead in a background
        thread using a single dedicated HDF5 handle.
    h5_file : tables.File or None, optional
        Optional already-open PyTables handle to reuse without closing it.

    Yields
    ------
    start : int
        Start offset within ``row_indices``.
    stop : int
        End offset within ``row_indices``.
    data : dict of str -> np.ndarray
        Mapping from column name to NumPy array of length ``stop - start``.
    """
    n_rows = len(row_indices)
    if n_rows == 0:
        return
    cols = tuple(columns)
    chunk_size = max(1, int(io_chunk_size))

    def _open_ctx():
        if h5_file is not None:
            return contextlib.nullcontext(h5_file)
        return tables.open_file(input_url, mode="r")

    if not prefetch or n_rows <= chunk_size:
        with _open_ctx() as active_h5:
            table = active_h5.get_node(image_table_path)
            for start in range(0, n_rows, chunk_size):
                stop = min(start + chunk_size, n_rows)
                yield (
                    start,
                    stop,
                    _read_table_rows(table, row_indices[start:stop], cols),
                )
        return

    def _produce(put_item: Any, stop_event: threading.Event) -> None:
        with _open_ctx() as active_h5:
            table = active_h5.get_node(image_table_path)
            for start in range(0, n_rows, chunk_size):
                if stop_event.is_set():
                    break
                stop = min(start + chunk_size, n_rows)
                block = _read_table_rows(table, row_indices[start:stop], cols)
                if not put_item((start, stop, block)):
                    break

    yield from _stream_with_prefetch(_produce, "lst1-hdf5-prefetch")


def iter_lst1_single_pass_blocks(
    input_url: Any,
    image_table_path: str,
    valid_event_ids: np.ndarray,
    columns: Sequence[str],
    *,
    io_chunk_size: int = 4096,
    prefetch: bool = True,
    h5_file: tables.File | None = None,
) -> Iterator[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Stream surviving rows in one sequential PyTables scan without ``col()``.

    Reads contiguous HDF5 macro-blocks ``table.read(start, stop)`` exactly once,
    resolves ``chunk['event_id']`` against ``valid_event_ids`` via vectorized
    ``np.searchsorted`` in memory, and yields only surviving rows and requested
    columns. This avoids scanning the entire table twice to read ``event_id``.

    Parameters
    ----------
    input_url : str or pathlib.Path
        Path to the input DL1 HDF5 file.
    image_table_path : str
        HDF5 node path of the image table.
    valid_event_ids : np.ndarray
        1D array of surviving ``event_id`` values from ``parameter_table``.
    columns : sequence of str
        Image-table columns to extract for surviving rows.
    io_chunk_size : int, default=4096
        Raw HDF5 rows read per macro-block (aligned to table chunksize when
        possible).
    prefetch : bool, default=True
        If ``True`` and multiple macro-blocks are required, prefetch blocks in
        a background thread with a single dedicated HDF5 handle.
    h5_file : tables.File or None, optional
        Optional already-open PyTables handle to reuse without closing it.

    Yields
    ------
    param_indices : np.ndarray
        1D ``int64`` indices into ``valid_event_ids`` matching the yielded rows.
    data : dict of str -> np.ndarray
        Mapping from each requested column name to contiguous surviving slices.
    """
    sorted_val, val_order, has_dup_val = _prepare_sorted_valid_lookup(valid_event_ids)
    if len(sorted_val) == 0:
        return

    cols = tuple(columns)
    base_chunk = max(1, int(io_chunk_size))

    def _open_ctx():
        if h5_file is not None:
            return contextlib.nullcontext(h5_file)
        return tables.open_file(input_url, mode="r")

    def _align_step(table: tables.Table) -> int:
        chunkshape = getattr(table, "chunkshape", None)
        if chunkshape and len(chunkshape) > 0 and int(chunkshape[0]) > 1:
            c0 = int(chunkshape[0])
            if base_chunk >= c0:
                return (base_chunk // c0) * c0
        return base_chunk

    def _extract_block(
        table: tables.Table, start: int, stop: int
    ) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
        raw_chunk = table.read(start, stop)
        local_idx, param_idx = _match_chunk_against_valid(
            raw_chunk["event_id"], sorted_val, val_order, has_dup_val
        )
        if len(local_idx) == 0:
            return None
        all_match = (
            len(local_idx) == len(raw_chunk)
            and local_idx[0] == 0
            and local_idx[-1] == len(raw_chunk) - 1
            and bool(np.all(local_idx[1:] - local_idx[:-1] == 1))
        )
        if all_match:
            data = {col: np.ascontiguousarray(raw_chunk[col]) for col in cols}
        else:
            data = {col: raw_chunk[col][local_idx] for col in cols}
        return param_idx, data

    if not prefetch:
        with _open_ctx() as active_h5:
            table = active_h5.get_node(image_table_path)
            table_len = len(table)
            step = _align_step(table)
            for start in range(0, table_len, step):
                stop = min(start + step, table_len)
                res = _extract_block(table, start, stop)
                if res is not None:
                    yield res
        return

    def _produce(put_item: Any, stop_event: threading.Event) -> None:
        with _open_ctx() as active_h5:
            table = active_h5.get_node(image_table_path)
            table_len = len(table)
            step = _align_step(table)
            for start in range(0, table_len, step):
                if stop_event.is_set():
                    break
                stop = min(start + step, table_len)
                res = _extract_block(table, start, stop)
                if res is not None and not put_item(res):
                    break

    yield from _stream_with_prefetch(_produce, "lst1-hdf5-prefetch")
