"""Tests for cgroup-aware RAM loading, staging, and page-cache preloading utilities."""

import logging
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from ctapipe.core import Provenance
from ctapipe.io import read_table, write_table

from ctlearn.io import memory


def _create_sample_h5(path: Path, n_rows: int = 16) -> Path:
    tbl = Table(
        {
            "obs_id": np.full(n_rows, 10, dtype=np.int64),
            "event_id": np.arange(n_rows, dtype=np.int64),
            "val": np.linspace(0.0, 1.0, n_rows, dtype=np.float32),
        }
    )
    write_table(tbl, path, "/events", overwrite=True)
    return path


def test_get_available_memory_bytes_meminfo_and_cgroup_v2(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        8388608 kB\nMemAvailable:    4194304 kB\n")
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("0::/user.slice/job_123\n")
    cg2_root = tmp_path / "cg2"
    (cg2_root / "user.slice" / "job_123").mkdir(parents=True)
    (cg2_root / "memory.max").write_text("max\n")
    (cg2_root / "memory.current").write_text("0\n")
    # Limit in ancestor slice smaller than MemAvailable (2 GiB limit, 512 MiB used -> 1.5 GiB left)
    (cg2_root / "user.slice" / "memory.max").write_text(str(2 * 1024**3))
    (cg2_root / "user.slice" / "memory.current").write_text(str(512 * 1024**2))

    monkeypatch.setattr(memory, "_MEMINFO_PATH", meminfo)
    monkeypatch.setattr(memory, "_PROC_CGROUP_PATH", proc_cgroup)
    monkeypatch.setattr(memory, "_CGROUP_V2_ROOT", cg2_root)
    monkeypatch.setattr(memory, "_CGROUP_V1_MEMORY_ROOT", tmp_path / "missing_cg1")

    avail = memory.get_available_memory_bytes()
    assert avail == 2 * 1024**3 - 512 * 1024**2


def test_get_available_memory_bytes_cgroup_v1_and_missing(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree:         2097152 kB\n")
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("4:memory:/slurm/uid_1000/job_99\n")
    cg1_root = tmp_path / "cg1"
    leaf = cg1_root / "slurm" / "uid_1000" / "job_99"
    leaf.mkdir(parents=True)
    # Huge sentinel at root should be ignored; leaf has 1 GiB limit, 256 MiB used.
    (cg1_root / "memory.limit_in_bytes").write_text(str((1 << 62)))
    (cg1_root / "memory.usage_in_bytes").write_text("0")
    (leaf / "memory.limit_in_bytes").write_text(str(1024**3))
    (leaf / "memory.usage_in_bytes").write_text(str(256 * 1024**2))

    monkeypatch.setattr(memory, "_MEMINFO_PATH", meminfo)
    monkeypatch.setattr(memory, "_PROC_CGROUP_PATH", proc_cgroup)
    monkeypatch.setattr(memory, "_CGROUP_V2_ROOT", tmp_path / "missing_cg2")
    monkeypatch.setattr(memory, "_CGROUP_V1_MEMORY_ROOT", cg1_root)

    assert memory.get_available_memory_bytes() == 1024**3 - 256 * 1024**2

    monkeypatch.setattr(memory, "_MEMINFO_PATH", tmp_path / "missing_meminfo")
    monkeypatch.setattr(memory, "_CGROUP_V1_MEMORY_ROOT", tmp_path / "missing_cg1_2")
    assert memory.get_available_memory_bytes() is None


def test_has_memory_budget(monkeypatch):
    # 4 GiB available, 75% = 3 GiB, avail - 1 GiB = 3 GiB -> allowed = 3 GiB
    ok, avail = memory.has_memory_budget(2 * 1024**3, available_bytes=4 * 1024**3)
    assert ok and avail == 4 * 1024**3
    ok, _ = memory.has_memory_budget(3 * 1024**3 + 1, available_bytes=4 * 1024**3)
    assert not ok
    # Less than 1 GiB headroom leaves 0 allowed budget
    ok, _ = memory.has_memory_budget(1024, available_bytes=512 * 1024**2)
    assert not ok
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: None)
    assert memory.has_memory_budget(100, available_bytes=None) == (True, None)


def test_open_hdf5_input_ram_and_fallback(tmp_path, monkeypatch, caplog):
    in_path = _create_sample_h5(tmp_path / "sample.h5")

    h5_disk, active_disk = memory.open_hdf5_input(in_path, load_in_memory=False)
    try:
        assert not active_disk
        assert read_table(h5_disk, "/events")["event_id"][-1] == 15
    finally:
        h5_disk.close()

    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 8 * 1024**3)
    h5_ram, active_ram = memory.open_hdf5_input(in_path, load_in_memory=True)
    try:
        assert active_ram
        assert read_table(h5_ram, "/events")["event_id"][-1] == 15
    finally:
        h5_ram.close()

    # Insufficient RAM triggers warning and graceful disk fallback
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 1024)
    with caplog.at_level(logging.WARNING):
        h5_fb, active_fb = memory.open_hdf5_input(in_path, load_in_memory=True)
        try:
            assert not active_fb
            assert read_table(h5_fb, "/events")["event_id"][-1] == 15
        finally:
            h5_fb.close()
    assert "Skipping H5FD_CORE" in caplog.text


def test_open_hdf5_output_ram_overwrite_and_fallback(tmp_path, monkeypatch, caplog):
    out_path = tmp_path / "out.h5"

    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 8 * 1024**3)
    h5_out, active = memory.open_hdf5_output(
        out_path, mode="w", overwrite=False, load_in_memory=True
    )
    assert active
    write_table(Table({"x": np.arange(5)}), h5_out, "/t", overwrite=True)
    h5_out.close()

    assert out_path.exists()
    assert len(read_table(out_path, "/t")) == 5

    with pytest.raises(OSError, match="already exists"):
        memory.open_hdf5_output(out_path, mode="w", overwrite=False)

    out_fb = tmp_path / "out_fb.h5"
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 1024)
    with caplog.at_level(logging.WARNING):
        h5_fb, active_fb = memory.open_hdf5_output(
            out_fb, mode="w", overwrite=True, load_in_memory=True
        )
        assert not active_fb
        write_table(Table({"x": np.arange(3)}), h5_fb, "/t", overwrite=True)
        h5_fb.close()
    assert len(read_table(out_fb, "/t")) == 3
    assert "Skipping in-memory H5FD_CORE" in caplog.text


def test_ram_staging_dir_parallel_commit_and_cleanup(tmp_path, monkeypatch):
    shm_fake = tmp_path / "fake_shm"
    shm_fake.mkdir()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    f1 = dir_a / "dup.bin"
    f2 = dir_b / "dup.bin"
    f1.write_bytes(b"first-payload-" * 100)
    f2.write_bytes(b"second-payload-" * 100)

    staging = memory.RamStagingDir(shm_dir=shm_fake)
    staged_root = staging.root
    assert staged_root.is_dir()

    staged_list = staging.stage_files_parallel([f1, f2], subdir="signal", max_workers=2)
    assert len(staged_list) == 2
    assert staged_list[0] != staged_list[1]
    assert staged_list[0].read_bytes() == f1.read_bytes()
    assert staged_list[1].read_bytes() == f2.read_bytes()

    dst = tmp_path / "nested" / "committed.bin"
    staging.commit_output(staged_list[1], dst)
    assert dst.read_bytes() == f2.read_bytes()

    # Commit failure cleans up temporary sibling file
    monkeypatch.setattr(
        memory.os, "replace", lambda *a, **kw: (_ for _ in ()).throw(OSError("boom"))
    )
    with pytest.raises(OSError, match="boom"):
        staging.commit_output(staged_list[0], dst)
    leftover_tmps = [p for p in dst.parent.iterdir() if p.name.startswith(".")]
    assert leftover_tmps == []

    staging.cleanup()
    staging.cleanup()  # idempotent
    assert not staged_root.exists()


def test_preload_files_to_page_cache(tmp_path, monkeypatch, caplog):
    assert memory.preload_files_to_page_cache([]) == (0, 0)

    f1 = tmp_path / "f1.bin"
    f2 = tmp_path / "f2.bin"
    f1.write_bytes(b"a" * 4096)
    f2.write_bytes(b"b" * 4096)

    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 8 * 1024**3)
    n_files, total_bytes = memory.preload_files_to_page_cache(
        [f1, f2, f1], max_workers=2
    )
    assert n_files == 2
    assert total_bytes == 8192

    # Truncated budget allowing only f1 (4096 bytes) under min_headroom=0
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 6000)
    with caplog.at_level(logging.WARNING):
        n_part, bytes_part = memory.preload_files_to_page_cache(
            [f1, f2], budget_fraction=0.75, min_headroom_bytes=0
        )
    assert n_part == 1
    assert bytes_part == 4096
    assert "Preloading 1/2 input file(s)" in caplog.text


def test_rewrite_provenance_urls(tmp_path):
    prov = Provenance()
    prov.clear()
    prov.start_activity("test_rewrite")
    try:
        staged_in = str(tmp_path / "shm" / "in.h5")
        staged_out = str(tmp_path / "shm" / "out.h5")
        real_in = str(tmp_path / "real" / "in.h5")
        real_out = str(tmp_path / "real" / "out.h5")
        prov.add_input_file(staged_in, role="r", add_meta=False)
        prov.add_output_file(staged_out, role="w", add_meta=False)

        memory.rewrite_provenance_urls({staged_in: real_in, staged_out: real_out})

        act = prov.current_activity
        assert act.input[0]["url"] == real_in
        assert act.output[0]["url"] == real_out
    finally:
        prov.finish_activity("test_rewrite")
        prov.clear()
