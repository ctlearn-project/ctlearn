"""RAM loading, persistent-handle HDF5 I/O, and page-cache preloading helpers."""

__all__ = [
    "RamStagingDir",
    "get_available_memory_bytes",
    "get_shm_free_bytes",
    "has_memory_budget",
    "open_hdf5_input",
    "open_hdf5_output",
    "preload_files_to_page_cache",
    "rewrite_provenance_urls",
]

import atexit
import contextlib
import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any, Self

import tables
from ctapipe.core import Provenance

_logger = logging.getLogger(__name__)

_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_CGROUP_V1_MEMORY_ROOT = Path("/sys/fs/cgroup/memory")
_CGROUP_V1_UNLIMITED_THRESHOLD = 1 << 60
_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_DEFAULT_OUTPUT_ESTIMATE_BYTES = 64 * 1024 * 1024


def _read_int_file(path: Path) -> int | None:
    """Return an integer parsed from a proc/sysfs file, or ``None``."""
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_meminfo_available_bytes(meminfo_path: Path) -> int | None:
    """Parse ``MemAvailable`` (or fallback ``MemFree``) from ``/proc/meminfo``."""
    try:
        content = meminfo_path.read_text(encoding="utf-8")
    except OSError:
        return None

    mem_free: int | None = None
    for line in content.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * 1024
                except ValueError:
                    return None
        elif line.startswith("MemFree:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    mem_free = int(parts[1]) * 1024
                except ValueError:
                    mem_free = None
    return mem_free


def _read_cgroup_paths(proc_cgroup_path: Path) -> tuple[str | None, str | None]:
    """Return ``(cgroup_v2_relpath, cgroup_v1_memory_relpath)`` if present."""
    try:
        lines = proc_cgroup_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None

    v2_rel: str | None = None
    v1_mem_rel: str | None = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, relpath = parts
        rel = relpath.lstrip("/")
        if controllers == "":
            v2_rel = rel
        elif "memory" in controllers.split(","):
            v1_mem_rel = rel
    return v2_rel, v1_mem_rel


def _iter_cgroup_dirs(root: Path, relpath: str | None) -> list[Path]:
    """Return candidate cgroup directories from process leaf up to ``root``."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    if relpath:
        cur = root / relpath
        while True:
            if cur not in seen:
                dirs.append(cur)
                seen.add(cur)
            if cur == root or cur.parent == cur:
                break
            cur = cur.parent
    if root not in seen:
        dirs.append(root)
    return dirs


def get_available_memory_bytes() -> int | None:
    """Return safe available RAM in bytes considering host and cgroup limits.

    Combines Linux ``/proc/meminfo`` (``MemAvailable``) with cgroup v2
    (``memory.max`` / ``memory.current``) and cgroup v1
    (``memory.limit_in_bytes`` / ``memory.usage_in_bytes``) limits when
    readable, returning the minimum available headroom in bytes, or ``None`` if
    no limit source is available.
    """
    estimates: list[int] = []

    meminfo_avail = _read_meminfo_available_bytes(_MEMINFO_PATH)
    if meminfo_avail is not None:
        estimates.append(max(0, meminfo_avail))

    v2_rel, v1_mem_rel = _read_cgroup_paths(_PROC_CGROUP_PATH)

    for cdir in _iter_cgroup_dirs(_CGROUP_V2_ROOT, v2_rel):
        limit = _read_int_file(cdir / "memory.max")
        usage = _read_int_file(cdir / "memory.current")
        if limit is not None and usage is not None:
            estimates.append(max(0, limit - usage))

    for cdir in _iter_cgroup_dirs(_CGROUP_V1_MEMORY_ROOT, v1_mem_rel):
        limit = _read_int_file(cdir / "memory.limit_in_bytes")
        usage = _read_int_file(cdir / "memory.usage_in_bytes")
        if (
            limit is not None
            and usage is not None
            and limit < _CGROUP_V1_UNLIMITED_THRESHOLD
        ):
            estimates.append(max(0, limit - usage))

    if not estimates:
        return None
    return max(0, min(estimates))


def get_shm_free_bytes(
    shm_dir: str
    | Path = "/dev/shm",  # NOSONAR: read-only disk_usage probe on Linux tmpfs
) -> int | None:
    """Return free bytes in ``shm_dir`` if it exists and is writable."""
    path = Path(shm_dir)
    try:
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            return None
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def has_memory_budget(
    required_bytes: int,
    *,
    budget_fraction: float = 0.75,
    min_headroom_bytes: int = 1024**3,
    available_bytes: int | None = None,
) -> tuple[bool, int | None]:
    """Return ``(fits_budget, available_bytes)`` for ``required_bytes``."""
    req = max(0, int(required_bytes))
    avail = (
        get_available_memory_bytes()
        if available_bytes is None
        else max(0, int(available_bytes))
    )
    if avail is None:
        return True, None
    allowed = max(0, min(int(avail * budget_fraction), avail - min_headroom_bytes))
    return req <= allowed, avail


def _resolve_logger(logger: Any) -> Any:
    return logger if logger is not None else _logger


def open_hdf5_input(
    path: str | Path,
    *,
    load_in_memory: bool = False,
    budget_fraction: float = 0.75,
    min_headroom_bytes: int = 1024**3,
    logger: Any = None,
) -> tuple[tables.File, bool]:
    """Open an input HDF5 file, optionally preloading it into RAM with ``H5FD_CORE``.

    Returns ``(h5_file, in_memory_active)``. When ``load_in_memory=True`` and
    available memory is insufficient or the driver fails, logs a warning and
    falls back transparently to disk-backed I/O.
    """
    log = _resolve_logger(logger)
    in_path = Path(path)
    if load_in_memory:
        file_size = in_path.stat().st_size
        fits, avail = has_memory_budget(
            file_size,
            budget_fraction=budget_fraction,
            min_headroom_bytes=min_headroom_bytes,
        )
        if fits:
            t0 = perf_counter()
            try:
                h5 = tables.open_file(
                    os.fspath(in_path),
                    mode="r",
                    driver="H5FD_CORE",
                    driver_core_backing_store=0,
                )
            except (OSError, MemoryError, tables.HDF5ExtError) as exc:
                log.warning(
                    "Failed to load '%s' into RAM with H5FD_CORE (%s); "
                    "falling back to disk I/O.",
                    in_path,
                    exc,
                )
            else:
                elapsed = perf_counter() - t0
                log.info(
                    "Loaded input HDF5 '%s' into RAM (%.1f MiB in %.2fs)",
                    in_path,
                    file_size / (1024**2),
                    elapsed,
                )
                return h5, True
        else:
            avail_str = (
                f"{avail / (1024**2):.1f} MiB" if avail is not None else "unknown"
            )
            log.warning(
                "Skipping H5FD_CORE RAM load for '%s' (%.1f MiB exceeds safe "
                "budget for %s available RAM); using disk I/O.",
                in_path,
                file_size / (1024**2),
                avail_str,
            )

    return tables.open_file(os.fspath(in_path), mode="r"), False


def open_hdf5_output(
    path: str | Path,
    *,
    mode: str = "w",
    overwrite: bool = False,
    load_in_memory: bool = False,
    estimated_size_bytes: int | None = None,
    budget_fraction: float = 0.75,
    min_headroom_bytes: int = 1024**3,
    logger: Any = None,
) -> tuple[tables.File, bool]:
    """Open an output HDF5 handle, optionally buffered in RAM via ``H5FD_CORE``.

    Returns ``(h5_file, in_memory_active)``. With ``H5FD_CORE`` and
    ``driver_core_backing_store=1``, PyTables flushes changes sequentially to
    ``path`` when the returned handle is closed.
    """
    log = _resolve_logger(logger)
    out_path = Path(path)
    if mode == "w" and out_path.exists() and not overwrite:
        raise OSError(
            f"Output file '{out_path}' already exists and overwrite=False; "
            "pass --overwrite to replace it."
        )

    if load_in_memory:
        if estimated_size_bytes is not None:
            req_bytes = max(0, int(estimated_size_bytes))
        elif mode in ("r+", "a") and out_path.exists():
            req_bytes = out_path.stat().st_size
        else:
            req_bytes = _DEFAULT_OUTPUT_ESTIMATE_BYTES

        fits, avail = has_memory_budget(
            req_bytes,
            budget_fraction=budget_fraction,
            min_headroom_bytes=min_headroom_bytes,
        )
        if fits:
            try:
                h5 = tables.open_file(
                    os.fspath(out_path),
                    mode=mode,
                    driver="H5FD_CORE",
                    driver_core_backing_store=1,
                )
            except (OSError, MemoryError, tables.HDF5ExtError) as exc:
                log.warning(
                    "Failed to open '%s' with in-memory H5FD_CORE buffering (%s); "
                    "falling back to disk I/O.",
                    out_path,
                    exc,
                )
            else:
                log.info(
                    "Opened output HDF5 '%s' with in-memory H5FD_CORE buffering (mode=%s)",
                    out_path,
                    mode,
                )
                return h5, True
        else:
            avail_str = (
                f"{avail / (1024**2):.1f} MiB" if avail is not None else "unknown"
            )
            log.warning(
                "Skipping in-memory H5FD_CORE buffering for output '%s' "
                "(%.1f MiB estimate exceeds safe budget for %s available RAM); "
                "using disk I/O.",
                out_path,
                req_bytes / (1024**2),
                avail_str,
            )

    return tables.open_file(os.fspath(out_path), mode=mode), False


def _copy_file_chunked(
    src_path: Path, dst_path: Path, *, chunk_size: int = _DEFAULT_CHUNK_BYTES
) -> int:
    """Copy ``src_path`` to ``dst_path`` sequentially using bounded buffers."""
    buf = bytearray(max(65536, int(chunk_size)))
    mv = memoryview(buf)
    total = 0
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        while True:
            n_read = src.readinto(buf)
            if not n_read:
                break
            dst.write(mv[:n_read])
            total += n_read
    return total


class RamStagingDir:
    """Managed temporary RAM-backed staging directory (typically ``/dev/shm``)."""

    def __init__(
        self,
        shm_dir: str
        | Path = "/dev/shm",  # NOSONAR: mkdtemp creates exclusive 0o700 subdir
        prefix: str = "ctlearn_ram_",
    ) -> None:
        self.root = Path(tempfile.mkdtemp(prefix=prefix, dir=os.fspath(shm_dir)))
        self._closed = False
        atexit.register(self.cleanup)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def stage_file(
        self,
        src_path: str | Path,
        *,
        subdir: str | None = None,
        unique_prefix: str | None = None,
        chunk_size: int = _DEFAULT_CHUNK_BYTES,
    ) -> Path:
        """Copy ``src_path`` into the RAM staging directory and return staged path."""
        src = Path(src_path)
        target_dir = self.root / subdir if subdir else self.root
        target_dir.mkdir(parents=True, exist_ok=True)
        name = f"{unique_prefix}{src.name}" if unique_prefix else src.name
        dst = target_dir / name
        _copy_file_chunked(src, dst, chunk_size=chunk_size)
        return dst

    def stage_files_parallel(
        self,
        paths: Sequence[str | Path],
        *,
        subdir: str | None = None,
        max_workers: int = 8,
        chunk_size: int = _DEFAULT_CHUNK_BYTES,
    ) -> list[Path]:
        """Stage ``paths`` into RAM concurrently, preserving input order."""
        if not paths:
            return []
        workers = max(1, min(int(max_workers), len(paths)))
        if workers == 1:
            return [
                self.stage_file(
                    path,
                    subdir=subdir,
                    unique_prefix=f"{idx:05d}_",
                    chunk_size=chunk_size,
                )
                for idx, path in enumerate(paths)
            ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    self.stage_file,
                    path,
                    subdir=subdir,
                    unique_prefix=f"{idx:05d}_",
                    chunk_size=chunk_size,
                )
                for idx, path in enumerate(paths)
            ]
            return [fut.result() for fut in futures]

    def commit_output(
        self,
        staged_path: str | Path,
        dst_path: str | Path,
        *,
        chunk_size: int = _DEFAULT_CHUNK_BYTES,
    ) -> Path:
        """Write a staged file atomically to ``dst_path`` via a sibling temp file."""
        src = Path(staged_path)
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            _copy_file_chunked(src, tmp_dst, chunk_size=chunk_size)
            os.replace(tmp_dst, dst)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_dst.unlink(missing_ok=True)
            raise
        return dst

    def cleanup(self) -> None:
        """Idempotently remove the staging directory and unregister ``atexit``."""
        if self._closed:
            return
        self._closed = True
        shutil.rmtree(self.root, ignore_errors=True)
        with contextlib.suppress(Exception):
            atexit.unregister(self.cleanup)


def _warm_single_file(path: Path, chunk_size: int) -> int:
    """Read ``path`` sequentially into OS page cache and return bytes read."""
    buf = bytearray(max(65536, int(chunk_size)))
    total = 0
    with path.open("rb") as f:
        while True:
            n_read = f.readinto(buf)
            if not n_read:
                break
            total += n_read
    return total


def preload_files_to_page_cache(
    paths: Sequence[str | Path],
    *,
    budget_fraction: float = 0.70,
    min_headroom_bytes: int = 1024**3,
    max_workers: int = 8,
    chunk_size: int = _DEFAULT_CHUNK_BYTES,
    logger: Any = None,
) -> tuple[int, int]:
    """Warm OS page cache with sequential reads of ``paths`` within RAM budget.

    Returns ``(n_files_warmed, total_bytes_read)``.
    """
    log = _resolve_logger(logger)
    unique_paths = list(dict.fromkeys(Path(p) for p in paths))
    if not unique_paths:
        return 0, 0

    avail = get_available_memory_bytes()
    allowed = (
        None
        if avail is None
        else max(0, min(int(avail * budget_fraction), avail - min_headroom_bytes))
    )

    selected: list[Path] = []
    cumulative = 0
    for path in unique_paths:
        size = path.stat().st_size
        if allowed is not None and cumulative + size > allowed:
            break
        selected.append(path)
        cumulative += size

    if len(selected) < len(unique_paths):
        avail_str = f"{avail / (1024**2):.1f} MiB" if avail is not None else "unknown"
        log.warning(
            "Preloading %d/%d input file(s) into OS page cache "
            "(%.1f MiB fits safe budget for %s available RAM).",
            len(selected),
            len(unique_paths),
            cumulative / (1024**2),
            avail_str,
        )

    if not selected:
        return 0, 0

    t0 = perf_counter()
    workers = max(1, min(int(max_workers), len(selected)))
    if workers == 1:
        total_read = sum(_warm_single_file(p, chunk_size) for p in selected)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            total_read = sum(
                pool.map(lambda p: _warm_single_file(p, chunk_size), selected)
            )
    elapsed = perf_counter() - t0
    rate_mib_s = (total_read / (1024**2)) / elapsed if elapsed > 0 else 0.0
    log.info(
        "Preloaded %d file(s) (%.1f MiB) into OS page cache in %.2fs (%.1f MiB/s)",
        len(selected),
        total_read / (1024**2),
        elapsed,
        rate_mib_s,
    )
    return len(selected), total_read


def rewrite_provenance_urls(replacements: dict[str, str]) -> None:
    """Replace staged file URLs in active ``ctapipe.core.Provenance`` entries."""
    activity = Provenance().current_activity
    if activity is None or not replacements:
        return

    norm_map: dict[str, str] = {}
    for src, dst in replacements.items():
        dst_str = os.fspath(dst)
        norm_map[os.fspath(src)] = dst_str
        norm_map[os.path.abspath(src)] = dst_str

    for entries in (activity.input, activity.output):
        if not entries:
            continue
        for entry in entries:
            url = entry.get("url")
            if not url:
                continue
            url_str = os.fspath(url)
            replacement = norm_map.get(url_str) or norm_map.get(
                os.path.abspath(url_str)
            )
            if replacement is not None:
                entry["url"] = replacement
