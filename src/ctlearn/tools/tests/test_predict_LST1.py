import shutil
from os.path import abspath

import ctao_datamodel.models.dataproducts as dp
import numpy as np
import pytest
import tables
from astropy.table import Column
from ctao_datamodel.models.common import SiteID
from ctapipe.core import Provenance, run_tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.io import TableLoader, read_table, write_table
from ctapipe.io.hdf5dataformat import (
    DL1_TEL_GROUP,
    DL2_EVENT_STATISTICS_GROUP,
    DL2_TEL_ENERGY_GROUP,
    DL2_TEL_PARTICLETYPE_GROUP,
)
from ctapipe.io.metadata import read_ctao_metadata, write_product_metadata_hdf5
from ctapipe.tools.merge import MergeTool
from dl1_data_handler.io.reader.image import get_unmapped_image
from traitlets.config.loader import Config

from ctlearn import __version__ as ctlearn_version
from ctlearn.conftest import MODEL_FILE_FORMATS, _create_mock_lst1_dl1_file
from ctlearn.io import memory
from ctlearn.tools import LST1PredictionTool
from ctlearn.tools import predict_LST1 as predict_lst1_mod

# Columns that should be present in the output DL2 file
REQUIRED_COLUMNS = [
    "event_id",
    "obs_id",
    "CTLearnCameraReconstructor_tel_alt",
    "CTLearnCameraReconstructor_alt",
    "CTLearnCameraReconstructor_tel_az",
    "CTLearnCameraReconstructor_az",
    "CTLearnClassifier_tel_prediction",
    "CTLearnClassifier_prediction",
    "CTLearnRegressor_tel_energy",
    "CTLearnRegressor_energy",
    "CTLearnCameraReconstructor_tel_is_valid",
    "CTLearnCameraReconstructor_is_valid",
    "CTLearnClassifier_tel_is_valid",
    "CTLearnClassifier_is_valid",
    "CTLearnRegressor_tel_is_valid",
    "CTLearnRegressor_is_valid",
    "CTLearnCameraReconstructor_telescopes",
    "CTLearnClassifier_telescopes",
    "CTLearnRegressor_telescopes",
]


@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_predict_mono_model_with_lst1_mock_data(
    tmp_path, ctlearn_trained_dl1_mono_models, mock_lst1_dl1_file, framework
):
    """
    Test LST1PredictionTool using trained mono models and mock LST-1 DL1 files.
    Each test run gets its own isolated temp directories.
    """
    model_dir = tmp_path / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    dl2_dir = tmp_path / "dl2_output"
    dl2_dir.mkdir(parents=True, exist_ok=True)
    # Hardcopy the trained models to the model directory
    telescope_type = "LST"
    for reco_task in ["type", "energy", "cameradirection"]:
        key = f"{framework}_{telescope_type}_{reco_task}"
        shutil.copy(
            ctlearn_trained_dl1_mono_models[key],
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}",
        )
        model_file = (
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}"
        )
        assert model_file.exists(), f"Trained mono model file not found for {key}"
    # Check that the mock LST1 DL1 file was created
    assert mock_lst1_dl1_file.exists(), "Mock LST1 DL1 file not found"
    output_file = dl2_dir / f"mock_lst1_{framework}_predictions.dl2.h5"
    override_obs_id = 123456
    # Build command-line arguments for LST1PredictionTool
    argv = [
        f"--input_url={mock_lst1_dl1_file}",
        f"--output={output_file}",
        f"--LST1PredictionTool.override_obs_id={override_obs_id}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        f"--type_model={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_type.{MODEL_FILE_FORMATS[framework]}",
        f"--energy_model={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_energy.{MODEL_FILE_FORMATS[framework]}",
        f"--cameradirection_model={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_cameradirection.{MODEL_FILE_FORMATS[framework]}",
        "--dl1-features",
        "--dl2-telescope",
        "--overwrite",
    ]
    # Run LST1PredictionTool
    tool = LST1PredictionTool()
    assert run_tool(tool, argv=argv, cwd=tmp_path) == 0
    assert tool.transforms == {
        "image_scale": 0.0,
        "image_offset": 0,
        "peak_time_scale": 0.0,
        "peak_time_offset": 0,
    }
    # Check that the output DL2 file was created
    assert output_file.exists(), "Output DL2 file not created"
    # Check that the created DL2 file can be read with the TableLoader
    allowed_tels = [1]
    with TableLoader(
        output_file, pointing=True, focal_length_choice="EFFECTIVE"
    ) as loader:
        # Check telescope-wise data
        tel_events = loader.read_telescope_events_by_id(
            telescopes=allowed_tels, dl1_parameters=True, dl2=True
        )
        for tel_id in allowed_tels:
            assert len(tel_events[tel_id]) > 0
            assert tel_events[tel_id]["obs_id"][0] == override_obs_id
            for col in REQUIRED_COLUMNS + [
                "tel_id",
                "hillas_intensity",
                "telescope_pointing_azimuth",
                "telescope_pointing_altitude",
            ]:
                if "_tel_" not in col:
                    continue
                assert col in tel_events[tel_id].colnames, (
                    f"{col} missing in DL2 file {output_file.name}"
                )
                assert tel_events[tel_id][col][0] is not np.nan, (
                    f"{col} has NaN values in DL2 file {output_file.name}"
                )
        # Check subarray-wise data
        subarray_events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(subarray_events) > 0
        for col in REQUIRED_COLUMNS:
            if "_tel_" in col:
                continue
            assert col in subarray_events.colnames, (
                f"{col} missing in DL2 file {output_file.name}"
            )
            assert subarray_events[col][0] is not np.nan, (
                f"{col} has NaN values in DL2 file {output_file.name}"
            )
    # Check that the DL1 feature table was created and contains the expected columns
    feature_table_path = f"{DL1_TEL_GROUP}/features/CTLearn/tel_{allowed_tels[0]:03d}"
    feature_table = read_table(output_file, feature_table_path)
    assert len(feature_table) > 0, (
        f"DL1 feature table missing or empty at {feature_table_path}"
    )
    for col in ["particletype", "energy", "geometry"]:
        assert f"CTLearn_tel_{col}_feature_vectors" in feature_table.colnames, (
            f"{col} missing in DL1 feature table {feature_table_path}"
        )


def test_lst1_prediction_rejects_mapper_shape_mismatch(
    tmp_path, mock_lst1_dl1_file, ctlearn_trained_dl1_mono_models
):
    model = ctlearn_trained_dl1_mono_models["Keras_LST_energy"]
    tool = LST1PredictionTool()
    argv = [
        f"--input_url={mock_lst1_dl1_file}",
        f"--output={tmp_path / 'axial_mapper.dl2.h5'}",
        f"--energy_model={model}",
        "--LST1PredictionTool.image_mapper_type=AxialMapper",
    ]

    with pytest.raises(ToolConfigurationError, match="input shape of the model"):
        run_tool(tool, argv=argv, cwd=tmp_path)


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("dl1_features", [False, True])
def test_lst1_fast_pipeline_parity_and_filtering(
    tmp_path, ctlearn_trained_dl1_mono_models, framework, dl1_features
):
    """Verify fast LST-1 macro-block prediction parity against per-event reference."""
    dl1_path = _create_mock_lst1_dl1_file(
        tmp_path / "unsorted_filtered.dl1.h5", n_events=8, random_seed=42
    )
    # Permute rows to test unsorted event_id resolution and introduce filtered events
    with tables.open_file(dl1_path, mode="r+") as h5f:
        img_node = h5f.get_node("/dl1/event/telescope/image/LST_LSTCam")
        par_node = h5f.get_node("/dl1/event/telescope/parameters/LST_LSTCam")
        img_data = img_node.read()
        par_data = par_node.read()
        perm = np.array([5, 2, 7, 0, 4, 1, 6, 3])
        img_data = img_data[perm]
        par_data = par_data[perm]
        # Event at row 1 fails event_type == 32; row 4 fails intensity > 50
        par_data["event_type"][1] = 1
        par_data["intensity"][4] = 10.0
        img_node[:] = img_data
        par_node[:] = par_data

    # Also add selected_gain_channel column so we can test fallback query in another pass
    img_tbl = read_table(dl1_path, "/dl1/event/telescope/image/LST_LSTCam")
    img_tbl.add_column(
        Column(np.zeros(len(img_tbl), dtype=np.int8), name="selected_gain_channel")
    )
    img_tbl["selected_gain_channel"][0] = 1
    write_table(
        img_tbl, dl1_path, "/dl1/event/telescope/image/LST_LSTCam", overwrite=True
    )

    type_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_type"]
    energy_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_energy"]
    dir_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_cameradirection"]

    out_fast = tmp_path / f"fast_{framework}_{dl1_features}.dl2.h5"
    argv = [
        f"--input_url={dl1_path}",
        f"--output={out_fast}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.io_chunk_size=3",
        "--LST1PredictionTool.prefetch=True",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        f"--type_model={type_model}",
        f"--energy_model={energy_model}",
        f"--cameradirection_model={dir_model}",
        "--dl2-telescope",
        "--overwrite",
    ]
    if dl1_features:
        argv.append("--dl1-features")

    tool = LST1PredictionTool()
    assert run_tool(tool, argv=argv, cwd=tmp_path) == 0

    # Reference computation via dl1_data_handler.get_unmapped_image + _predict_batch
    par_tbl = read_table(dl1_path, "/dl1/event/telescope/parameters/LST_LSTCam")
    img_tbl_read = read_table(dl1_path, "/dl1/event/telescope/image/LST_LSTCam")
    valid_mask = (par_tbl["event_type"] == 32) & (par_tbl["intensity"] > 50)
    surviving_eids = set(par_tbl["event_id"][valid_mask])

    ref_by_eid = {}
    for row in img_tbl_read:
        eid = int(row["event_id"])
        if eid not in surviving_eids:
            continue
        unmapped = get_unmapped_image(row, tool.channels, tool.transforms)
        mapped = tool.image_mapper.map_image(unmapped)[None, ...]
        _, t_pred = tool._predict_batch(tool.backbone_type, tool.head_type, mapped)
        if framework == "PyTorch":
            from scipy.special import softmax

            t_pred = softmax(t_pred, axis=1)
        _, e_pred = tool._predict_batch(tool.backbone_energy, tool.head_energy, mapped)
        ref_by_eid[eid] = (float(t_pred[0, 1]), float(10.0 ** e_pred[0, 0]))

    dl2_type = read_table(
        out_fast, f"{DL2_TEL_PARTICLETYPE_GROUP}/CTLearnClassifier/tel_001"
    )
    dl2_energy = read_table(
        out_fast, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001"
    )
    energy_col = dl2_energy["CTLearnRegressor_tel_energy"]
    energy_tev = (
        energy_col.to_value("TeV")
        if hasattr(energy_col, "to_value")
        else np.asarray(energy_col, dtype=np.float64)
    )
    assert len(dl2_type) == 8
    assert int(dl2_type["CTLearnClassifier_tel_is_valid"].sum()) == len(surviving_eids)
    for row_t, val_e in zip(dl2_type, energy_tev):
        eid = int(row_t["event_id"])
        if eid in ref_by_eid:
            ref_t, ref_e = ref_by_eid[eid]
            assert row_t["CTLearnClassifier_tel_is_valid"]
            assert np.isclose(
                row_t["CTLearnClassifier_tel_prediction"], ref_t, rtol=1e-3, atol=1e-4
            )
            assert np.isclose(val_e, ref_e, rtol=1e-3, atol=1e-4)
        else:
            assert not row_t["CTLearnClassifier_tel_is_valid"]
            assert np.isnan(row_t["CTLearnClassifier_tel_prediction"])
            assert np.isnan(val_e)

    if dl1_features:
        feature_table = read_table(
            out_fast, f"{DL1_TEL_GROUP}/features/CTLearn/tel_001"
        )
        assert len(feature_table) == len(dl2_type)
        assert np.array_equal(feature_table["obs_id"], dl2_type["obs_id"])
        assert np.array_equal(feature_table["event_id"], dl2_type["event_id"])
        assert np.array_equal(feature_table["tel_id"], dl2_type["tel_id"])
        assert np.all(feature_table["event_id"][:-1] <= feature_table["event_id"][1:])
        assert np.array_equal(
            feature_table["CTLearn_tel_is_valid"],
            dl2_type["CTLearnClassifier_tel_is_valid"],
        )

    # Verify image-table quality fallback when a criterion references selected_gain_channel
    if not dl1_features:
        out_fb = tmp_path / f"fb_{framework}.dl2.h5"
        fb_config = Config(
            {
                "TableQualityQuery": {
                    "quality_criteria": [
                        ("> 50 phe", "hillas_intensity > 50"),
                        ("hg", "selected_gain_channel == 0"),
                    ]
                }
            }
        )
        assert (
            run_tool(
                LST1PredictionTool(config=fb_config),
                argv=[
                    f"--input_url={dl1_path}",
                    f"--output={out_fb}",
                    "--LST1PredictionTool.batch_size=2",
                    "--LST1PredictionTool.io_chunk_size=3",
                    f"--energy_model={energy_model}",
                    "--dl2-telescope",
                    "--overwrite",
                ],
                cwd=tmp_path,
            )
            == 0
        )
        dl2_fb = read_table(out_fb, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001")
        # Row 0 had selected_gain_channel == 1, so one additional event is excluded
        assert (
            int(dl2_fb["CTLearnRegressor_tel_is_valid"].sum())
            == len(surviving_eids) - 1
        )


@pytest.mark.parametrize("dl1_features", [False, True])
def test_lst1_empty_filtered_events_and_custom_predict_batch(
    tmp_path, ctlearn_trained_dl1_mono_models, monkeypatch, dl1_features
):
    """Verify 0-passing-event edge cases (both param & fallback) and _predict_batch hook."""
    dl1_path = _create_mock_lst1_dl1_file(
        tmp_path / "empty_cuts.dl1.h5", n_events=4, random_seed=11
    )
    img_tbl = read_table(dl1_path, "/dl1/event/telescope/image/LST_LSTCam")
    img_tbl.add_column(
        Column(np.ones(len(img_tbl), dtype=np.int8), name="selected_gain_channel")
    )
    write_table(
        img_tbl, dl1_path, "/dl1/event/telescope/image/LST_LSTCam", overwrite=True
    )

    energy_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_energy"]
    type_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_type"]
    dir_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_cameradirection"]

    # 1) Parameter cut filtering out all events
    param_zero_cfg = Config(
        {
            "TableQualityQuery": {
                "quality_criteria": [("> 1e9", "hillas_intensity > 1e9")]
            }
        }
    )
    out_param_zero = tmp_path / f"param_zero_{dl1_features}.dl2.h5"
    argv_common = [
        f"--input_url={dl1_path}",
        "--LST1PredictionTool.batch_size=2",
        f"--type_model={type_model}",
        f"--energy_model={energy_model}",
        f"--cameradirection_model={dir_model}",
        "--dl2-telescope",
        "--overwrite",
    ]
    if dl1_features:
        argv_common.append("--dl1-features")
    assert (
        run_tool(
            LST1PredictionTool(config=param_zero_cfg),
            argv=argv_common + [f"--output={out_param_zero}"],
            cwd=tmp_path,
        )
        == 0
    )
    tbl_p0 = read_table(
        out_param_zero, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001"
    )
    assert len(tbl_p0) == 4
    assert int(tbl_p0["CTLearnRegressor_tel_is_valid"].sum()) == 0

    # 2) Image-table fallback filtering out all events
    img_zero_cfg = Config(
        {
            "TableQualityQuery": {
                "quality_criteria": [("hg", "selected_gain_channel == 0")]
            }
        }
    )
    out_img_zero = tmp_path / f"img_zero_{dl1_features}.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(config=img_zero_cfg),
            argv=argv_common + [f"--output={out_img_zero}"],
            cwd=tmp_path,
        )
        == 0
    )
    tbl_i0 = read_table(
        out_img_zero, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001"
    )
    assert len(tbl_i0) == 4
    assert int(tbl_i0["CTLearnRegressor_tel_is_valid"].sum()) == 0

    # 3) Class-level monkeypatch of LST1PredictionTool._predict_batch must be honored
    if not dl1_features:
        hook_calls = 0
        orig_predict_batch = LST1PredictionTool._predict_batch

        def wrapped_predict_batch(self, backbone, head, input_data):
            nonlocal hook_calls
            hook_calls += 1
            return orig_predict_batch(self, backbone, head, input_data)

        monkeypatch.setattr(LST1PredictionTool, "_predict_batch", wrapped_predict_batch)
        out_hook = tmp_path / "hook.dl2.h5"
        assert (
            run_tool(
                LST1PredictionTool(),
                argv=[
                    f"--input_url={dl1_path}",
                    f"--output={out_hook}",
                    "--LST1PredictionTool.batch_size=2",
                    f"--energy_model={energy_model}",
                    "--overwrite",
                ],
                cwd=tmp_path,
            )
            == 0
        )
        assert hook_calls == 2


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_lst1_prediction_model_cache_reuse(
    tmp_path,
    ctlearn_trained_dl1_mono_models,
    mock_lst1_dl1_file,
    monkeypatch,
    framework,
):
    """Verify persistent-worker _load_model caching works across Tool instances."""
    energy_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_energy"]
    cached_entries = {}
    orig_load_model = LST1PredictionTool._load_model

    def cached_load_model(self, path):
        if path is None:
            return orig_load_model(self, path)
        key = str(path)
        if key not in cached_entries:
            cached_entries[key] = orig_load_model(self, path)
        return cached_entries[key]

    monkeypatch.setattr(LST1PredictionTool, "_load_model", cached_load_model)

    out1 = tmp_path / f"cache_run1_{framework}.dl2.h5"
    out2 = tmp_path / f"cache_run2_{framework}.dl2.h5"
    base_argv = [
        f"--input_url={mock_lst1_dl1_file}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        f"--energy_model={energy_model}",
        "--overwrite",
    ]
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=base_argv + [f"--output={out1}", "--no-dl1-features"],
            cwd=tmp_path,
        )
        == 0
    )
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=base_argv + [f"--output={out2}", "--no-dl1-features"],
            cwd=tmp_path,
        )
        == 0
    )
    assert len(cached_entries) == 1
    t1 = read_table(out1, "/dl2/event/subarray/energy/CTLearnRegressor")
    t2 = read_table(out2, "/dl2/event/subarray/energy/CTLearnRegressor")
    np.testing.assert_allclose(
        np.asarray(t1["CTLearnRegressor_energy"], dtype=np.float64),
        np.asarray(t2["CTLearnRegressor_energy"], dtype=np.float64),
        atol=1e-6,
        equal_nan=True,
    )


def test_lst1_ctao_metadata_provenance_and_merge(
    tmp_path, ctlearn_trained_dl1_mono_models, mock_lst1_dl1_file
):
    """Verify CTAO ProductMetadata, Provenance, DL2 event stats, and ctapipe-merge support."""
    type_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_type"]
    energy_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_energy"]
    dir_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_cameradirection"]

    out_101 = tmp_path / "obs_101.dl2.h5"
    out_102 = tmp_path / "obs_102.dl2.h5"
    common_argv = [
        f"--input_url={mock_lst1_dl1_file}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        f"--type_model={type_model}",
        f"--energy_model={energy_model}",
        f"--cameradirection_model={dir_model}",
        "--dl1-features",
        "--dl2-telescope",
        "--overwrite",
    ]

    Provenance().clear()
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_argv
            + [
                f"--output={out_101}",
                "--LST1PredictionTool.override_obs_id=101",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    prov_101 = Provenance().finished_activities[-1].provenance
    input_entries = {(item["url"], item["role"]) for item in prov_101["input"]}
    output_entries = {(item["url"], item["role"]) for item in prov_101["output"]}
    assert (abspath(mock_lst1_dl1_file), "DL1/Event") in input_entries
    for model_path in (type_model, energy_model, dir_model):
        assert (abspath(model_path), "Model") in input_entries
    assert (abspath(out_101), "DL2/Event") in output_entries
    assert prov_101["output"][-1]["reference_meta"] is not None

    meta_101 = read_ctao_metadata(out_101)
    assert meta_101.data.level == dp.DataLevel.DL2
    assert meta_101.data.type == dp.DataType.OBSERVATION
    assert meta_101.instance.obs_id == 101
    assert meta_101.instance.site_id == SiteID.CTAO_NORTH
    assert meta_101.instance.ae_class == dp.ArrayElementClass.TEL
    assert meta_101.instance.ae_id == 1
    assert meta_101.instance.sublevel_id == (
        dp.ProcessingSublevel.PARAMETERS
        | dp.ProcessingSublevel.GEOMETRY
        | dp.ProcessingSublevel.ENERGY
        | dp.ProcessingSublevel.GAMMANESS
    )
    assert meta_101.activity is not None
    assert meta_101.activity.name == "ctlearn-predict-LST1"
    assert meta_101.activity.software is not None
    assert meta_101.activity.software.name == "ctlearn"
    assert meta_101.activity.software.version == ctlearn_version
    with tables.open_file(out_101, mode="r") as h5f:
        assert "observation.location.latitude" in h5f.root._v_attrs
        assert "observation.location.longitude" in h5f.root._v_attrs
        assert "observation.location.height" in h5f.root._v_attrs

    for prefix in (
        "CTLearnClassifier",
        "CTLearnRegressor",
        "CTLearnCameraReconstructor",
    ):
        stats_tbl = read_table(out_101, f"{DL2_EVENT_STATISTICS_GROUP}/{prefix}")
        assert "criteria" in stats_tbl.colnames
        assert "counts" in stats_tbl.colnames
        assert "cumulative_counts" in stats_tbl.colnames
        assert "func" in stats_tbl.colnames
        assert stats_tbl["criteria"][0] == "TOTAL"
        assert int(stats_tbl["counts"][0]) == 4

    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_argv
            + [
                f"--output={out_102}",
                "--LST1PredictionTool.override_obs_id=102",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    merged_file = tmp_path / "merged_lst1.dl2.h5"
    assert (
        run_tool(
            MergeTool(),
            argv=[
                str(out_101),
                str(out_102),
                f"--output={merged_file}",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    assert merged_file.exists()

    merged_meta = read_ctao_metadata(merged_file)
    assert merged_meta.data.level == dp.DataLevel.DL2
    assert merged_meta.instance.obs_id is None
    with TableLoader(merged_file, focal_length_choice="EFFECTIVE") as loader:
        sub_events = loader.read_subarray_events(dl2=True)
        assert len(sub_events) == 8
        assert set(sub_events["obs_id"].tolist()) == {101, 102}
    merged_stats = read_table(
        merged_file, f"{DL2_EVENT_STATISTICS_GROUP}/CTLearnRegressor"
    )
    assert int(merged_stats["counts"][0]) == 8

    # Also verify DataLevel.DL1 when both DL2 outputs are disabled
    dl1_only_file = tmp_path / "dl1_only.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[
                f"--input_url={mock_lst1_dl1_file}",
                f"--output={dl1_only_file}",
                "--LST1PredictionTool.batch_size=2",
                f"--energy_model={energy_model}",
                "--no-dl2-subarray",
                "--no-dl2-telescope",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    dl1_only_meta = read_ctao_metadata(dl1_only_file)
    assert dl1_only_meta.data.level == dp.DataLevel.DL1
    assert dl1_only_meta.instance.sublevel_id == dp.ProcessingSublevel.PARAMETERS

    # Verify existing input CTAO metadata is preserved and updated cleanly
    input_with_meta = tmp_path / "input_with_meta.dl1.h5"
    shutil.copy(mock_lst1_dl1_file, input_with_meta)
    base_product = meta_101.model_copy(deep=True)
    base_product.data.level = dp.DataLevel.DL1
    base_product.contact = dp.Contact(
        name="LST Ops",
        email="ops@lst.example.org",
        organization="LST Consortium",
    )
    with tables.open_file(input_with_meta, mode="r+") as h5f:
        write_product_metadata_hdf5(base_product, h5f, remove_legacy=True)

    out_migrated = tmp_path / "migrated.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[
                f"--input_url={input_with_meta}",
                f"--output={out_migrated}",
                "--LST1PredictionTool.batch_size=2",
                "--LST1PredictionTool.override_obs_id=303",
                f"--energy_model={energy_model}",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    migrated_meta = read_ctao_metadata(out_migrated)
    assert migrated_meta.data.level == dp.DataLevel.DL2
    assert migrated_meta.instance.obs_id == 303
    assert migrated_meta.instance.sublevel_id == (
        dp.ProcessingSublevel.PARAMETERS | dp.ProcessingSublevel.ENERGY
    )
    assert migrated_meta.contact.name == "LST Ops"
    assert migrated_meta.activity.software.name == "ctlearn"


def test_lst1_feature_vector_table_sorted_with_quality_cuts(
    tmp_path, ctlearn_trained_dl1_mono_models
):
    """Verify feature_vector_table stays sorted by TELESCOPE_EVENT_KEYS when cuts drop events."""
    dl1_path = _create_mock_lst1_dl1_file(
        tmp_path / "cuts_fvs.dl1.h5", n_events=6, random_seed=7
    )
    # Reject middle events (event_id 2 and 4) via quality cut while keeping rows 0, 2, 4, 5
    with tables.open_file(dl1_path, mode="r+") as h5f:
        par_node = h5f.get_node("/dl1/event/telescope/parameters/LST_LSTCam")
        par_data = par_node.read()
        par_data["intensity"][:] = 100.0
        par_data["intensity"][1] = 10.0  # event_id 2 fails intensity > 50
        par_data["intensity"][3] = 5.0  # event_id 4 fails intensity > 50
        par_node[:] = par_data

    output_file = tmp_path / "sorted_fvs.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[
                f"--input_url={dl1_path}",
                f"--output={output_file}",
                "--LST1PredictionTool.batch_size=2",
                f"--type_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_type']}",
                f"--energy_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_energy']}",
                f"--cameradirection_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_cameradirection']}",
                "--dl1-features",
                "--dl2-telescope",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    dl2_energy = read_table(
        output_file, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001"
    )
    feature_table = read_table(output_file, f"{DL1_TEL_GROUP}/features/CTLearn/tel_001")
    assert list(feature_table["event_id"]) == [1, 2, 3, 4, 5, 6]
    assert np.array_equal(feature_table["obs_id"], dl2_energy["obs_id"])
    assert np.array_equal(feature_table["event_id"], dl2_energy["event_id"])
    assert np.array_equal(feature_table["tel_id"], dl2_energy["tel_id"])
    expected_valid = np.array([True, False, True, False, True, True])
    assert np.array_equal(feature_table["CTLearn_tel_is_valid"], expected_valid)
    assert np.array_equal(dl2_energy["CTLearnRegressor_tel_is_valid"], expected_valid)
    for col in (
        "CTLearn_tel_particletype_feature_vectors",
        "CTLearn_tel_energy_feature_vectors",
        "CTLearn_tel_geometry_feature_vectors",
    ):
        arr = np.asarray(feature_table[col])
        assert np.all(np.isfinite(arr[expected_valid]))
        assert np.all(np.isnan(arr[~expected_valid]))


def test_lst1_load_in_memory_parity_single_handle_and_fallbacks(
    tmp_path, ctlearn_trained_dl1_mono_models, monkeypatch
):
    """Verify --load-in-memory parity, single open I/O handles, overwrite, and fallback."""
    dl1_path = _create_mock_lst1_dl1_file(
        tmp_path / "ram_test.dl1.h5", n_events=8, random_seed=17
    )
    type_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_type"]
    energy_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_energy"]
    dir_model = ctlearn_trained_dl1_mono_models["PyTorch_LST_cameradirection"]

    disk_out = tmp_path / "disk.dl2.h5"
    ram_out = tmp_path / "ram.dl2.h5"
    base_args = [
        f"--input_url={dl1_path}",
        "--LST1PredictionTool.batch_size=4",
        "--LST1PredictionTool.io_chunk_size=4",
        f"--type_model={type_model}",
        f"--energy_model={energy_model}",
        f"--cameradirection_model={dir_model}",
        "--dl1-features",
        "--dl2-telescope",
        "--LST1PredictionTool.overwrite=True",
    ]

    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[*base_args, f"--output={disk_out}", "--no-load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )

    in_opens = []
    out_opens = []
    orig_open_in = predict_lst1_mod.open_hdf5_input
    orig_open_out = predict_lst1_mod.open_hdf5_output

    def tracked_open_in(path, **kwargs):
        in_opens.append((str(path), kwargs.get("load_in_memory")))
        return orig_open_in(path, **kwargs)

    def tracked_open_out(path, **kwargs):
        out_opens.append((str(path), kwargs.get("load_in_memory")))
        return orig_open_out(path, **kwargs)

    monkeypatch.setattr(predict_lst1_mod, "open_hdf5_input", tracked_open_in)
    monkeypatch.setattr(predict_lst1_mod, "open_hdf5_output", tracked_open_out)
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 8 * 1024**3)

    Provenance().clear()
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[*base_args, f"--output={ram_out}", "--load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )

    assert len(in_opens) == 1 and in_opens[0][1] is True
    assert len(out_opens) == 1 and out_opens[0][1] is True

    # Parity across DL2 tables, feature vectors, TableLoader, and CTAO metadata
    for group in (
        f"{DL2_TEL_PARTICLETYPE_GROUP}/CTLearnClassifier/tel_001",
        f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_001",
        f"{DL1_TEL_GROUP}/features/CTLearn/tel_001",
    ):
        t_disk = read_table(disk_out, group)
        t_ram = read_table(ram_out, group)
        assert len(t_ram) == len(t_disk)
        for col in t_disk.colnames:
            if np.issubdtype(t_disk[col].dtype, np.floating):
                assert np.allclose(t_ram[col], t_disk[col], atol=1e-6, equal_nan=True)
            else:
                assert np.array_equal(t_ram[col], t_disk[col])

    with TableLoader(disk_out) as ld_d, TableLoader(ram_out) as ld_r:
        ev_d = ld_d.read_subarray_events(dl2=True)
        ev_r = ld_r.read_subarray_events(dl2=True)
        for col in ("CTLearnClassifier_prediction", "CTLearnRegressor_energy"):
            assert np.allclose(ev_r[col], ev_d[col], atol=1e-6, equal_nan=True)

    ram_meta = read_ctao_metadata(ram_out)
    assert ram_meta.data.level == dp.DataLevel.DL2

    # Merge compatibility with ctapipe-merge
    ram_out_2 = tmp_path / "ram2.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[
                *base_args,
                f"--output={ram_out_2}",
                "--LST1PredictionTool.override_obs_id=202",
                "--load-in-memory",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    merged = tmp_path / "merged_ram.dl2.h5"
    assert (
        run_tool(
            MergeTool(),
            argv=[str(ram_out), str(ram_out_2), f"--output={merged}"],
            cwd=tmp_path,
        )
        == 0
    )
    assert merged.exists()

    # Overwrite=False on existing file fails cleanly even with --load-in-memory
    with pytest.raises(OSError, match="already exists"):
        run_tool(
            LST1PredictionTool(),
            argv=[
                f"--input_url={dl1_path}",
                f"--output={ram_out}",
                "--LST1PredictionTool.batch_size=4",
                f"--energy_model={energy_model}",
                "--LST1PredictionTool.overwrite=False",
                "--load-in-memory",
            ],
            cwd=tmp_path,
        )

    # Low RAM budget triggers graceful fallback to disk I/O without failing
    monkeypatch.setattr(memory, "get_available_memory_bytes", lambda: 1024)
    fb_out = tmp_path / "fallback.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[*base_args, f"--output={fb_out}", "--load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )
    assert fb_out.exists()
