"""Tests for ``ctlearn.tools.select_subarray_events``."""

import json
import time
import uuid
import warnings
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import astropy.units as u
import ctao_datamodel.models.dataproducts as dp
import numpy as np
import pytest
import tables
from astropy.coordinates import EarthLocation
from astropy.table import Table
from astropy.time import Time
from ctao_datamodel.models.dataproducts import DataLevel, ProcessingSublevel
from ctapipe.core import ToolConfigurationError, run_tool
from ctapipe.instrument import (
    CameraDescription,
    CameraGeometry,
    CameraReadout,
    OpticsDescription,
    SubarrayDescription,
    TelescopeDescription,
)
from ctapipe.io import TableLoader, read_table, write_table
from ctapipe.io.datawriter import DATA_MODEL_VERSION
from ctapipe.io.hdf5dataformat import (
    DL0_SUBARRAY_TRIGGER_TABLE,
    DL1_SUBARRAY_TRIGGER_TABLE,
    DL1_TEL_PARAMETERS_GROUP,
    OBSERVATION_BLOCK_TABLE,
)
from ctapipe.io.metadata import (
    Contact,
    Curation,
    LegacyMetadataWarning,
    SiteID,
    read_ctao_metadata,
    write_product_metadata_hdf5,
)
from ctapipe.io.tableloader import IndexNotMatching

from ctlearn.tools.select_subarray_events import SelectSubarrayEvents, main

SCRIPT_PATH = (
    Path(__file__).resolve().parents[4] / "scripts" / "select_subarray_events.py"
)

TASK_SPECS = (
    ("particle_type", "CTLearnClassifier", "prediction"),
    ("energy", "CTLearnRegressor", "energy"),
    ("geometry", "CTLearnSkyReconstructor", "alt"),
)

TASK_SUBLEVELS = {
    "particle_type": ProcessingSublevel.GAMMANESS,
    "energy": ProcessingSublevel.ENERGY,
    "geometry": ProcessingSublevel.GEOMETRY,
}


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


def _write_dl2_file(
    path,
    tel_ids,
    task_tables,
    *,
    trigger_table_path=DL1_SUBARRAY_TRIGGER_TABLE,
    trigger_obs_ids=None,
    trigger_event_ids=None,
    include_dl1_parameters=False,
):
    """Write a synthetic DL2 HDF5 file with CTAO ProductMetadata."""
    subarray = _build_test_subarray(tel_ids)
    subarray.to_hdf(path, overwrite=True)

    sublevel = ProcessingSublevel(0)
    if include_dl1_parameters:
        sublevel |= ProcessingSublevel.PARAMETERS
    for task in task_tables:
        if task in TASK_SUBLEVELS:
            sublevel |= TASK_SUBLEVELS[task]

    now = Time.now()
    product = dp.Product(
        description="Synthetic DL2 test product",
        creation_time=now,
        data=dp.ProductType(
            level=DataLevel.DL2,
            division=dp.DataDivision.EVENT,
            association=dp.DataAssociation.SUBARRAY,
            type=dp.DataType.OBSERVATION_SIM,
        ),
        instance=dp.InstanceIdentifier(
            id=uuid.uuid4(),
            site_id=SiteID.CTAO_SOUTH,
            category=dp.DataProcessingCategory.C,
            sublevel_id=sublevel or None,
        ),
        curation=Curation().to_model(),
        model=dp.DataModel(name="ctapipe", version=DATA_MODEL_VERSION, url=None),
        contact=Contact().to_model(),
        activity=dp.Activity(
            process=dp.ObservatoryProcess.DATA_PROCESSING,
            name="synthetic-dl2",
            id=uuid.uuid4(),
            start=now,
            end=now,
            software=dp.Software(
                name="ctlearn",
                version="0.12.0",
                url="https://github.com/ctlearn-project/ctlearn",
            ),
            configuration_id="",
        ),
    )
    with tables.open_file(path, mode="a") as h5f:
        write_product_metadata_hdf5(product, h5f, remove_legacy=True)

    first_table = next(iter(task_tables.values()))
    trig_obs = (
        np.asarray(first_table["obs_id"], dtype=np.int64)
        if trigger_obs_ids is None
        else np.asarray(trigger_obs_ids, dtype=np.int64)
    )
    trig_evt = (
        np.asarray(first_table["event_id"], dtype=np.int64)
        if trigger_event_ids is None
        else np.asarray(trigger_event_ids, dtype=np.int64)
    )
    if trigger_table_path is not None:
        trigger_table = Table({"obs_id": trig_obs, "event_id": trig_evt})
        write_table(trigger_table, path, trigger_table_path, overwrite=True)
    else:
        obs_block = Table({"obs_id": np.unique(trig_obs)})
        write_table(obs_block, path, OBSERVATION_BLOCK_TABLE, overwrite=True)

    if include_dl1_parameters:
        first_tel = tel_ids[0]
        dl1_params = Table(
            {
                "obs_id": trig_obs,
                "event_id": trig_evt,
                "tel_id": np.full(len(trig_obs), first_tel, dtype=np.int16),
                "hillas_intensity": np.ones(len(trig_obs), dtype=np.float64),
            }
        )
        write_table(
            dl1_params,
            path,
            f"{DL1_TEL_PARAMETERS_GROUP}/tel_{first_tel:03d}",
            overwrite=True,
        )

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
    """Test subset masks, trigger order, TableLoader slicing, metadata, provenance."""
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
    prov_log = tmp_path / "select.provenance.log"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc = run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f1),
                str(f2),
                str(f4),
                f"--output={output_path}",
                f"--provenance-log={prov_log}",
            ],
        )
    assert rc == 0
    assert output_path.is_file()
    assert not any(issubclass(w.category, LegacyMetadataWarning) for w in caught)

    out_subarray = SubarrayDescription.from_hdf(
        output_path, focal_length_choice="EQUIVALENT"
    )
    assert [int(t) for t in out_subarray.tel_ids] == [7, 13, 15, 19]

    with warnings.catch_warnings(record=True) as meta_warnings:
        warnings.simplefilter("always")
        out_meta = read_ctao_metadata(output_path)
    assert not any(issubclass(w.category, LegacyMetadataWarning) for w in meta_warnings)
    assert out_meta.data.level == DataLevel.DL2
    assert out_meta.instance.sublevel_id == (
        ProcessingSublevel.GEOMETRY
        | ProcessingSublevel.ENERGY
        | ProcessingSublevel.GAMMANESS
    )
    assert out_meta.activity is not None
    assert out_meta.activity.name == "SelectSubarrayEvents"
    assert out_meta.activity.software.name == "ctlearn"

    prov_entries = json.loads(prov_log.read_text(encoding="utf-8"))
    last_activity = prov_entries[-1]
    dl2_inputs = {
        Path(entry["url"]).resolve()
        for entry in last_activity["input"]
        if entry["role"] == "DL2/Event"
    }
    assert dl2_inputs == {f1.resolve(), f2.resolve(), f4.resolve()}
    dl2_outputs = [
        Path(entry["url"]).resolve()
        for entry in last_activity["output"]
        if entry["role"] == "DL2/Event"
    ]
    assert dl2_outputs == [output_path.resolve()]

    # Output rows must preserve max_tels_file's trigger table row order:
    # [(2, 5), (1, 40), (1, 20), (1, 10), (1, 30)]
    expected_obs = np.array(obs_full)
    expected_evt = np.array(evt_full)
    expected_valid = np.array([True, False, True, True, True])
    expected_masks = np.array(
        [
            [False, True, False, True],  # (2, 5) from f2: 2 tels beat f4's 1 tel
            [False, False, False, False],  # (1, 40) from f4: invalid fallback
            [True, False, True, False],  # (1, 20) from f4: 2 tels beat f2's 1 tel
            [False, True, False, False],  # (1, 10) from f2: partial -> tel 13
            [False, False, True, False],  # (1, 30) from f1: 1D mask -> tel 15 only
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
            vals[[0, 2, 3, 4]],
            [base + 2.5, base + 4.2, base + 2.1, base + 1.3],
        )
        assert np.isnan(vals[1])

    with warnings.catch_warnings(record=True) as loader_warnings:
        warnings.simplefilter("always")
        with TableLoader(output_path, focal_length_choice="EQUIVALENT") as loader:
            sliced = loader.read_subarray_events(start=0, stop=2, dl2=True)
            full_events = loader.read_subarray_events(dl2=True)
    assert not any(issubclass(w.category, IndexNotMatching) for w in loader_warnings)

    np.testing.assert_array_equal(sliced["obs_id"], [2, 1])
    np.testing.assert_array_equal(sliced["event_id"], [5, 40])
    for offset, (_, prefix, col) in enumerate(TASK_SPECS):
        base = offset * 100.0
        assert np.isclose(sliced[f"{prefix}_{col}"][0], base + 2.5)
        assert np.isnan(sliced[f"{prefix}_{col}"][1])
        assert not np.ma.is_masked(sliced[f"{prefix}_{col}"][0])

    np.testing.assert_array_equal(full_events["obs_id"], expected_obs)
    np.testing.assert_array_equal(full_events["event_id"], expected_evt)
    np.testing.assert_allclose(
        full_events["CTLearnRegressor_energy"][[0, 2, 3, 4]],
        [102.5, 104.2, 102.1, 101.3],
    )


def test_select_subarray_events_input_dir_empty_subset_and_overwrite(tmp_path):
    """Test --input-dir discovery, DL1 downgrade prevention, and --overwrite."""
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
        include_dl1_parameters=True,
    )

    output_path = tmp_path / "selected.dl2.h5"
    output_path.write_bytes(b"stale")

    base_argv = [
        f"--input-dir={input_dir}",
        "--pattern=*.dl2.h5",
        "--reco-tasks=energy",
        f"--output={output_path}",
    ]
    with pytest.raises(ToolConfigurationError, match="overwrite=False"):
        run_tool(SelectSubarrayEvents(), argv=base_argv)

    tool = SelectSubarrayEvents()
    assert run_tool(tool, argv=[*base_argv, "--overwrite"]) == 0
    assert tool.overwrite is True

    out_meta = read_ctao_metadata(output_path)
    assert out_meta.data.level == DataLevel.DL2
    assert out_meta.instance.sublevel_id == (
        ProcessingSublevel.PARAMETERS | ProcessingSublevel.ENERGY
    )

    out_table = read_table(output_path, "/dl2/event/subarray/energy/CTLearnRegressor")
    assert len(out_table) == 2
    np.testing.assert_allclose(out_table["CTLearnRegressor_energy"], [1.5, 2.5])

    with TableLoader(output_path, focal_length_choice="EQUIVALENT") as loader:
        events = loader.read_subarray_events(start=0, stop=2, dl2=True)
    np.testing.assert_allclose(events["CTLearnRegressor_energy"], [1.5, 2.5])


def test_select_subarray_events_dl0_trigger_and_missing_trigger_fallback(tmp_path):
    """Test DL0_SUBARRAY_TRIGGER_TABLE order alignment and missing-trigger fallback."""
    obs_full = [2, 1, 1]
    evt_full = [9, 3, 1]
    t_sub = _make_task_table(
        [1, 2],
        [3, 9],
        [30.0, 90.0],
        [True, True],
        [[True], [True]],
        "energy",
        "CTLearnRegressor",
    )
    t_full = _make_task_table(
        obs_full,
        evt_full,
        [np.nan, np.nan, 10.0],
        [False, False, True],
        [[False, False], [False, False], [True, False]],
        "energy",
        "CTLearnRegressor",
    )

    f_sub = _write_dl2_file(
        tmp_path / "dl0_sub.dl2.h5",
        [7],
        {"energy": t_sub},
        trigger_table_path=DL0_SUBARRAY_TRIGGER_TABLE,
    )
    f_full_dl0 = _write_dl2_file(
        tmp_path / "dl0_full.dl2.h5",
        [7, 13],
        {"energy": t_full},
        trigger_table_path=DL0_SUBARRAY_TRIGGER_TABLE,
    )
    out_dl0 = tmp_path / "out_dl0.dl2.h5"
    assert (
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f_sub),
                str(f_full_dl0),
                "--reco-tasks=energy",
                f"--output={out_dl0}",
            ],
        )
        == 0
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with TableLoader(out_dl0, focal_length_choice="EQUIVALENT") as loader:
            sliced = loader.read_subarray_events(start=0, stop=2, dl2=True)
    assert not any(issubclass(w.category, IndexNotMatching) for w in caught)
    np.testing.assert_array_equal(sliced["obs_id"], [2, 1])
    np.testing.assert_array_equal(sliced["event_id"], [9, 3])
    np.testing.assert_allclose(sliced["CTLearnRegressor_energy"], [90.0, 30.0])

    # Missing trigger table falls back gracefully to sorted (obs_id, event_id) order
    f_full_notrig = _write_dl2_file(
        tmp_path / "notrig_full.dl2.h5",
        [7, 13],
        {"energy": t_full},
        trigger_table_path=None,
    )
    out_notrig = tmp_path / "out_notrig.dl2.h5"
    assert (
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f_sub),
                str(f_full_notrig),
                "--reco-tasks=energy",
                f"--output={out_notrig}",
            ],
        )
        == 0
    )
    notrig_table = read_table(out_notrig, "/dl2/event/subarray/energy/CTLearnRegressor")
    np.testing.assert_array_equal(notrig_table["obs_id"], [1, 1, 2])
    np.testing.assert_array_equal(notrig_table["event_id"], [1, 3, 9])
    np.testing.assert_allclose(
        notrig_table["CTLearnRegressor_energy"], [10.0, 30.0, 90.0]
    )


def test_select_subarray_events_validation_errors(tmp_path):
    """Test missing inputs, subset, length-mismatch, and duplicate validations."""
    # 0. Missing inputs
    with pytest.raises(ToolConfigurationError, match="No input files provided"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[f"--output={tmp_path / 'missing_inputs.h5'}"],
        )

    empty_dir = tmp_path / "empty_inputs"
    empty_dir.mkdir()
    with pytest.raises(ToolConfigurationError, match="No input files provided"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                f"--input-dir={empty_dir}",
                "--pattern=*.dl2.h5",
                f"--output={tmp_path / 'empty_dir.h5'}",
            ],
        )

    with pytest.raises(ToolConfigurationError, match="Input file\\(s\\) not found"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(tmp_path / "does_not_exist.dl2.h5"),
                f"--output={tmp_path / 'nonexistent.h5'}",
            ],
        )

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

    # 2. Output path matches input file
    with pytest.raises(ToolConfigurationError, match="matches one of the input files"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                "--reco-tasks=energy",
                f"--output={f3}",
                "--overwrite",
            ],
        )

    # 3. Multiple files with max_tels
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

    # 4. Duplicate telescope combination across subset files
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

    # 5. Subset file contains telescope ID absent from max_tels_file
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

    # 6. Unknown reco task
    with pytest.raises(ToolConfigurationError, match="Unknown reconstruction tasks"):
        run_tool(
            SelectSubarrayEvents(),
            argv=[
                str(f3),
                "--reco-tasks=nonexistent",
                f"--output={tmp_path / 'bad_task.h5'}",
            ],
        )

    # 7. Length mismatch from extra event in subset file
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

    # 8. Duplicate (obs_id, event_id) pairs in max_tels_file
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


def test_select_subarray_events_script_wrapper_reexports():
    """Verify ``scripts/select_subarray_events.py`` re-exports tool symbols."""
    spec = spec_from_file_location("select_subarray_events_script", SCRIPT_PATH)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.SelectSubarrayEvents is SelectSubarrayEvents
    assert module.main is main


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
    assert read_ctao_metadata(output_path).data.level == DataLevel.DL2

    out_table = read_table(output_path, "/dl2/event/subarray/energy/CTLearnRegressor")
    assert len(out_table) == n_events
    np.testing.assert_array_equal(out_table["event_id"], evt_full)
    # Events covered by subset f1 must be valid even when f4 was invalid
    assert np.all(out_table["CTLearnRegressor_is_valid"][evt_sub1])
    # Events not covered by any valid subset and invalid in f4 remain invalid with NaN
    untouched_invalid = (~valid_full) & (evt_full % 2 != 0) & (evt_full % 5 != 0)
    assert np.all(~out_table["CTLearnRegressor_is_valid"][untouched_invalid])
    assert np.all(np.isnan(out_table["CTLearnRegressor_energy"][untouched_invalid]))

    with TableLoader(output_path, focal_length_choice="EQUIVALENT") as loader:
        sliced = loader.read_subarray_events(start=0, stop=2, dl2=True)
    np.testing.assert_array_equal(sliced["event_id"], [0, 1])
