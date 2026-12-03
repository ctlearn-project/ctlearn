import shutil

import numpy as np
import pytest
import tables
from astropy.table import Column
from ctapipe.core import run_tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.io import TableLoader, read_table, write_table
from ctapipe.io.hdf5dataformat import (
    DL1_TEL_GROUP,
    DL2_TEL_ENERGY_GROUP,
    DL2_TEL_PARTICLETYPE_GROUP,
)
from dl1_data_handler.io.reader.image import get_unmapped_image
from traitlets.config.loader import Config

from ctlearn.conftest import MODEL_FILE_FORMATS, _create_mock_lst1_dl1_file
from ctlearn.tools import LST1PredictionTool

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
                row_t["CTLearnClassifier_tel_prediction"], ref_t, atol=1e-5
            )
            assert np.isclose(val_e, ref_e, atol=1e-5)
        else:
            assert not row_t["CTLearnClassifier_tel_is_valid"]
            assert np.isnan(row_t["CTLearnClassifier_tel_prediction"])
            assert np.isnan(val_e)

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
