"""Tests for ``scripts/select_subarray_events.py``."""

import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import tables
from astropy.coordinates import EarthLocation
from astropy.table import Table
from ctapipe.core import ToolConfigurationError, run_tool
from ctapipe.instrument import (
    CameraDescription,
    CameraGeometry,
    CameraReadout,
    OpticsDescription,
    SubarrayDescription,
    TelescopeDescription,
)
from ctapipe.io import metadata as ctapipe_metadata
from ctapipe.io import read_table, write_table

SCRIPT_PATH = (
    Path(__file__).resolve().parents[4] / "scripts" / "select_subarray_events.py"
)


def _load_select_subarray_module():
    spec = spec_from_file_location("select_subarray_events", SCRIPT_PATH)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SelectSubarrayEvents = _load_select_subarray_module().SelectSubarrayEvents

TASK_SPECS = (
    ("particle_type", "CTLearnClassifier", "prediction"),
    ("energy", "CTLearnRegressor", "energy"),
    ("geometry", "CTLearnSkyReconstructor", "alt"),
)


def _build_test_subarray(tel_ids):
    """Create a lightweight SubarrayDescription for the requested telescope IDs."""
    geom = CameraGeometry.make_rectangular(4, 4, (-0.1, 0.1), (-0.1, 0.1))
    readout = CameraReadout(
        "test",
        1.0 * u.GHz,
        np.ones((1, 5)),
        1.0 * u.ns,
        1,
        geom.n_pixels,
        5,
    )
    camera = CameraDescription("testcam", geometry=geom, readout=readout)
    optics = OpticsDescription(
        name="MST",
        size_type="MST",
        reflector_shape="DAVIES_COTTON",
        n_mirrors=1,
        equivalent_focal_length=16 * u.m,
        effective_focal_length=16 * u.m,
        mirror_area=100 * u.m**2,
        n_mirror_tiles=86,
    )
    tel_desc = TelescopeDescription("MST_test", optics=optics, camera=camera)
    ref_loc = EarthLocation.from_geodetic(-17.89 * u.deg, 28.76 * u.deg, 2200 * u.m)
    return SubarrayDescription(
        f"test_{'_'.join(map(str, tel_ids))}",
        tel_positions={tid: np.array([tid * 10.0, 0.0, 0.0]) * u.m for tid in tel_ids},
        tel_descriptions=dict.fromkeys(tel_ids, tel_desc),
        reference_location=ref_loc,
    )


def _write_dl2_file(path, tel_ids, task_tables):
    """Write a synthetic DL2 HDF5 file compatible with SelectSubarrayEvents."""
    subarray = _build_test_subarray(tel_ids)
    subarray.to_hdf(path, overwrite=True)

    ref = ctapipe_metadata.Reference(
        contact=ctapipe_metadata.Contact(),
        product=ctapipe_metadata.Product(
            data_levels=["DL2"], data_association="Subarray"
        ),
        process=ctapipe_metadata.Process(type_="Simulation"),
        activity=ctapipe_metadata.Activity(id_="00000000-0000-4000-8000-000000000000"),
        instrument=ctapipe_metadata.Instrument(site="CTAO-South"),
    )
    with tables.open_file(path, mode="a") as h5f:
        ctapipe_metadata.write_to_hdf5(ref.to_dict(), h5f)

    first_table = next(iter(task_tables.values()))
    trigger_table = Table(
        {
            "obs_id": np.asarray(first_table["obs_id"][:1], dtype=np.int64),
            "event_id": np.asarray(first_table["event_id"][:1], dtype=np.int64),
        }
    )
    write_table(trigger_table, path, "/dl1/event/subarray/trigger", overwrite=True)

    for reco_task, prefix, _ in TASK_SPECS:
        if reco_task in task_tables:
            write_table(
                task_tables[reco_task],
                path,
                f"/dl2/event/subarray/{reco_task}/{prefix}",
                overwrite=True,
            )
    return path


def _make_task_table(obs_ids, event_ids, values, is_valid, tel_masks, col_name, prefix):
    return Table(
        {
            "obs_id": np.asarray(obs_ids, dtype=np.int64),
            "event_id": np.asarray(event_ids, dtype=np.int64),
            f"{prefix}_{col_name}": np.asarray(values, dtype=np.float64),
            f"{prefix}_is_valid": np.asarray(is_valid, dtype=bool),
            f"{prefix}_telescopes": np.asarray(tel_masks, dtype=bool),
        }
    )


def test_select_subarray_events_subset_order_partial_masks_and_invalid_fallback(
    tmp_path,
):
    """Test non-max first file, 1D/partial masks, sorting, and NaN invalid fallback."""
    # Events deliberately unsorted with obs_id=2 before obs_id=1
    obs_full = [2, 1, 1, 1, 1]
    evt_full = [5, 40, 20, 10, 30]

    # File 1 (input_files[0]): 1 telescope [15] with 1D (n_rows,) telescope mask
    obs_1 = [1, 1, 2]
    evt_1 = [10, 30, 5]
    valid_1 = [False, True, False]
    mask_1d = [False, True, False]

    # File 2: 2 telescopes [13, 19] with partial masks (not all True!)
    obs_2 = [2, 1, 1]
    evt_2 = [5, 10, 20]
    valid_2 = [True, True, True]
    mask_2 = [
        [True, True],  # (2, 5): 2 tels -> beats full_4tel's 1 tel
        [True, False],  # (1, 10): ONLY tel 13 -> must NOT become [13, 19] all-True
        [True, False],  # (1, 20): 1 tel -> loses to full_4tel's 2 tels
    ]

    # File 3 (max_tels_file): 4 telescopes [7, 13, 15, 19]
    valid_4 = [True, False, True, False, False]
    mask_4 = [
        [True, False, False, False],  # (2, 5): 1 tel
        [False, False, False, False],  # (1, 40): invalid everywhere -> NaN fallback
        [True, False, True, False],  # (1, 20): 2 tels -> wins
        [False, False, False, False],  # (1, 10): invalid
        [False, False, False, False],  # (1, 30): invalid
    ]

    tables_1 = {}
    tables_2 = {}
    tables_4 = {}
    for offset, (task, prefix, col) in enumerate(TASK_SPECS):
        base = offset * 100.0
        tables_1[task] = _make_task_table(
            obs_1, evt_1, [np.nan, base + 1.3, np.nan], valid_1, mask_1d, col, prefix
        )
        tables_2[task] = _make_task_table(
            obs_2,
            evt_2,
            [base + 2.5, base + 2.1, base + 2.2],
            valid_2,
            mask_2,
            col,
            prefix,
        )
        tables_4[task] = _make_task_table(
            obs_full,
            evt_full,
            [base + 4.5, np.nan, base + 4.2, np.nan, np.nan],
            valid_4,
            mask_4,
            col,
            prefix,
        )

    f1 = _write_dl2_file(tmp_path / "subset_1tel.dl2.h5", [15], tables_1)
    f2 = _write_dl2_file(tmp_path / "subset_2tel.dl2.h5", [13, 19], tables_2)
    f4 = _write_dl2_file(tmp_path / "full_4tel.dl2.h5", [7, 13, 15, 19], tables_4)

    output_path = tmp_path / "nested" / "dir" / "combined.dl2.h5"
    assert (
        run_tool(
            SelectSubarrayEvents(),
            argv=[str(f1), str(f2), str(f4), f"--output={output_path}"],
        )
        == 0
    )
    assert output_path.is_file()

    out_subarray = SubarrayDescription.from_hdf(output_path)
    assert [int(t) for t in out_subarray.tel_ids] == [7, 13, 15, 19]

    expected_obs = np.array([1, 1, 1, 1, 2])
    expected_evt = np.array([10, 20, 30, 40, 5])
    expected_valid = np.array([True, True, True, False, True])
    expected_masks = np.array(
        [
            [False, True, False, False],  # from f2: partial [True, False] -> tel 13
            [True, False, True, False],  # from f4: 2 tels beat f2's 1 tel
            [False, False, True, False],  # from f1: 1D mask -> tel 15 only
            [False, False, False, False],  # from f4: invalid fallback
            [False, True, False, True],  # from f2: 2 tels beat f4's 1 tel
        ]
    )

    for offset, (task, prefix, col) in enumerate(TASK_SPECS):
        base = offset * 100.0
        out_table = read_table(output_path, f"/dl2/event/subarray/{task}/{prefix}")
        np.testing.assert_array_equal(out_table["obs_id"], expected_obs)
        np.testing.assert_array_equal(out_table["event_id"], expected_evt)
        np.testing.assert_array_equal(out_table[f"{prefix}_is_valid"], expected_valid)
        np.testing.assert_array_equal(out_table[f"{prefix}_telescopes"], expected_masks)

        vals = out_table[f"{prefix}_{col}"]
        np.testing.assert_allclose(
            vals[[0, 1, 2, 4]],
            [base + 2.1, base + 4.2, base + 1.3, base + 2.5],
        )
        assert np.isnan(vals[3])


def test_select_subarray_events_input_dir_empty_subset_and_overwrite(tmp_path):
    """Test --input-dir discovery, subset with 0 valid rows, and --overwrite."""
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()

    obs = [1, 1]
    evt = [1, 2]
    tables_sub = {
        "energy": _make_task_table(
            obs,
            evt,
            [np.nan, np.nan],
            [False, False],
            [[False, False], [False, False]],
            "energy",
            "CTLearnRegressor",
        )
    }
    tables_full = {
        "energy": _make_task_table(
            obs,
            evt,
            [1.5, 2.5],
            [True, True],
            [[True, True, False], [True, False, True]],
            "energy",
            "CTLearnRegressor",
        )
    }

    _write_dl2_file(
        input_dir / "a_sub.dl2.h5",
        [7, 13],
        {"energy": tables_sub["energy"]},
    )
    _write_dl2_file(
        input_dir / "b_full.dl2.h5",
        [7, 13, 15],
        {"energy": tables_full["energy"]},
    )

    output_path = tmp_path / "selected.dl2.h5"
    output_path.write_bytes(b"stale")

    argv = [
        f"--input-dir={input_dir}",
        "--pattern=*.dl2.h5",
        "--reco-tasks=energy",
        f"--output={output_path}",
        "--overwrite",
    ]
    assert run_tool(SelectSubarrayEvents(), argv=argv) == 0

    out_table = read_table(output_path, "/dl2/event/subarray/energy/CTLearnRegressor")
    assert len(out_table) == 2
    np.testing.assert_allclose(out_table["CTLearnRegressor_energy"], [1.5, 2.5])


def test_select_subarray_events_validation_errors(tmp_path):
    """Test configuration, subset, length-mismatch, and duplicate validations."""
    base_table = _make_task_table(
        [1, 1],
        [10, 20],
        [1.0, 2.0],
        [True, True],
        [[True, True, False], [True, False, True]],
        "energy",
        "CTLearnRegressor",
    )
    f3 = _write_dl2_file(tmp_path / "f3.dl2.h5", [7, 13, 15], {"energy": base_table})

    # 1. Duplicate input file
    with pytest.raises(ToolConfigurationError, match="Same file given multiple times"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                str(f3),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'dup_file.h5'}",
            ],
        )

    # 2. Multiple files with max_tels
    f3_other = _write_dl2_file(
        tmp_path / "f3_other.dl2.h5", [7, 13, 19], {"energy": base_table}
    )
    with pytest.raises(
        ToolConfigurationError, match="Expected exactly one file with 3 telescopes"
    ):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                str(f3_other),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'two_max.h5'}",
            ],
        )

    # 3. Duplicate telescope combination across subset files
    sub_2_table = _make_task_table(
        [1, 1],
        [10, 20],
        [1.0, 2.0],
        [True, True],
        [[True, False], [False, True]],
        "energy",
        "CTLearnRegressor",
    )
    f2_a = _write_dl2_file(tmp_path / "f2_a.dl2.h5", [7, 13], {"energy": sub_2_table})
    f2_b = _write_dl2_file(tmp_path / "f2_b.dl2.h5", [7, 13], {"energy": sub_2_table})
    with pytest.raises(
        ToolConfigurationError, match="Duplicate telescope combination found"
    ):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                str(f2_a),
                str(f2_b),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'dup_comb.h5'}",
            ],
        )

    # 4. Subset file contains telescope ID absent from max_tels_file
    f1_outside = _write_dl2_file(
        tmp_path / "f1_outside.dl2.h5",
        [99],
        {
            "energy": _make_task_table(
                [1], [10], [1.0], [True], [True], "energy", "CTLearnRegressor"
            )
        },
    )
    with pytest.raises(ToolConfigurationError, match="not present in"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                str(f1_outside),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'outside_tel.h5'}",
            ],
        )

    # 5. Unknown reco task
    with pytest.raises(ToolConfigurationError, match="Unknown reconstruction tasks"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                "--reco-tasks=nonexistent",
                f"--output={tmp_path / 'bad_task.h5'}",
            ],
        )

    # 6. Length mismatch from extra event in subset file
    f2_extra = _write_dl2_file(
        tmp_path / "f2_extra.dl2.h5",
        [7, 13],
        {
            "energy": _make_task_table(
                [1, 1, 1],
                [10, 20, 999],
                [1.0, 2.0, 3.0],
                [True, True, True],
                [[True, True], [True, True], [True, False]],
                "energy",
                "CTLearnRegressor",
            )
        },
    )
    with pytest.raises(ValueError, match="Length mismatch for energy"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                str(f2_extra),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'len_mismatch.h5'}",
            ],
        )

    # 7. Duplicate (obs_id, event_id) pairs in max_tels_file
    f3_dup = _write_dl2_file(
        tmp_path / "f3_dup.dl2.h5",
        [7, 13, 15],
        {
            "energy": _make_task_table(
                [1, 1],
                [10, 10],
                [1.0, 2.0],
                [True, True],
                [[True, True, False], [True, True, True]],
                "energy",
                "CTLearnRegressor",
            )
        },
    )
    with pytest.raises(
        ValueError, match=r"Duplicate \(obs_id, event_id\) pairs found in energy"
    ):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3_dup),
                "--reco-tasks=energy",
                f"--output={tmp_path / 'dup_events.h5'}",
            ],
        )

    # Direct check on unsorted duplicate table
    with pytest.raises(
        ValueError, match=r"Duplicate \(obs_id, event_id\) pairs found in energy"
    ):
        SelectSubarrayEvents._validate_unique_events(
            Table({"obs_id": [2, 1, 2], "event_id": [5, 1, 5]}),
            "energy",
            is_sorted=False,
        )


def test_select_subarray_events_benchmark_50k_rows(tmp_path):
    """Verify vectorized selection on 50,000 events completes well under 1.5s."""
    n_events = 50_000
    rng = np.random.default_rng(123)

    obs_full = np.ones(n_events, dtype=np.int64)
    evt_full = np.arange(n_events, dtype=np.int64)
    val_full = rng.uniform(0.1, 10.0, size=n_events)
    valid_full = rng.random(n_events) > 0.25
    val_full[~valid_full] = np.nan
    mask_full = rng.random((n_events, 4)) > 0.4
    mask_full[~valid_full] = False

    evt_sub2 = evt_full[::2]
    n_sub2 = len(evt_sub2)
    mask_sub2 = rng.random((n_sub2, 2)) > 0.3

    evt_sub1 = evt_full[::5]
    n_sub1 = len(evt_sub1)
    mask_sub1 = np.ones(n_sub1, dtype=bool)

    f1 = _write_dl2_file(
        tmp_path / "bench_1tel.dl2.h5",
        [13],
        {
            "energy": _make_task_table(
                np.ones(n_sub1, dtype=np.int64),
                evt_sub1,
                rng.uniform(0.1, 10.0, size=n_sub1),
                np.ones(n_sub1, dtype=bool),
                mask_sub1,
                "energy",
                "CTLearnRegressor",
            )
        },
    )
    f2 = _write_dl2_file(
        tmp_path / "bench_2tel.dl2.h5",
        [7, 15],
        {
            "energy": _make_task_table(
                np.ones(n_sub2, dtype=np.int64),
                evt_sub2,
                rng.uniform(0.1, 10.0, size=n_sub2),
                np.ones(n_sub2, dtype=bool),
                mask_sub2,
                "energy",
                "CTLearnRegressor",
            )
        },
    )
    f4 = _write_dl2_file(
        tmp_path / "bench_4tel.dl2.h5",
        [7, 13, 15, 19],
        {
            "energy": _make_task_table(
                obs_full,
                evt_full,
                val_full,
                valid_full,
                mask_full,
                "energy",
                "CTLearnRegressor",
            )
        },
    )

    output_path = tmp_path / "bench_selected.dl2.h5"
    start = time.perf_counter()
    rc = run_tool(
        SelectSubarrayEvents(),
        argv=[
            str(f1),
            str(f2),
            str(f4),
            "--reco-tasks=energy",
            f"--output={output_path}",
        ],
    )
    elapsed = time.perf_counter() - start

    assert rc == 0
    assert elapsed < 1.5, f"50k-row selection took {elapsed:.3f}s (>= 1.5s)"

    out_table = read_table(output_path, "/dl2/event/subarray/energy/CTLearnRegressor")
    assert len(out_table) == n_events
    np.testing.assert_array_equal(out_table["event_id"], evt_full)
    # Events covered by subset f1 must be valid even when f4 was invalid
    assert np.all(out_table["CTLearnRegressor_is_valid"][evt_sub1])
    # Events not covered by any valid subset and invalid in f4 remain invalid with NaN
    untouched_invalid = (~valid_full) & (evt_full % 2 != 0) & (evt_full % 5 != 0)
    assert np.all(~out_table["CTLearnRegressor_is_valid"][untouched_invalid])
    assert np.all(np.isnan(out_table["CTLearnRegressor_energy"][untouched_invalid]))
