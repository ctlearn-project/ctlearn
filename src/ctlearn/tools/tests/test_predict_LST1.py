import importlib.util
import shutil

import numpy as np
import pytest
from ctapipe.core import run_tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.io import TableLoader, read_table
from ctapipe.io.hdf5dataformat import DL1_TEL_GROUP

from ctlearn.conftest import MODEL_FILE_FORMATS
from ctlearn.tools import LST1PredictionTool

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None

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


@pytest.mark.skipif(
    not (HAS_ONNX and HAS_ONNXRUNTIME),
    reason="Optional dependencies 'onnx' and 'onnxruntime' are required.",
)
@pytest.mark.parametrize("embed_mapper", [False, True])
def test_predict_lst1_onnx_models_match_pytorch(
    tmp_path, ctlearn_trained_dl1_mono_models, mock_lst1_dl1_file, embed_mapper
):
    """Export trained PyTorch LST mono models to ONNX and verify DL2 parity."""
    from ctlearn.inference.export import export_pytorch_to_onnx

    onnx_dir = tmp_path / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    pt_models = {}
    onnx_models = {}
    for reco_task in ["type", "energy", "cameradirection"]:
        key = f"PyTorch_LST_{reco_task}"
        pt_models[reco_task] = ctlearn_trained_dl1_mono_models[key]
        onnx_path = onnx_dir / f"{reco_task}.onnx"
        export_pytorch_to_onnx(
            pt_models[reco_task],
            onnx_path,
            embed_mapper=embed_mapper,
            mapper_mode="auto",
            include_features=True,
        )
        onnx_models[reco_task] = onnx_path

    dl2_pt = tmp_path / "pytorch.dl2.h5"
    dl2_onnx = tmp_path / "onnx.dl2.h5"
    common_args = [
        f"--input_url={mock_lst1_dl1_file}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        "--dl1-features",
        "--dl2-telescope",
        "--overwrite",
    ]

    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_args
            + [
                f"--output={dl2_pt}",
                f"--type_model={pt_models['type']}",
                f"--energy_model={pt_models['energy']}",
                f"--cameradirection_model={pt_models['cameradirection']}",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    onnx_tool = LST1PredictionTool()
    assert (
        run_tool(
            onnx_tool,
            argv=common_args
            + [
                f"--output={dl2_onnx}",
                f"--type_model={onnx_models['type']}",
                f"--energy_model={onnx_models['energy']}",
                f"--cameradirection_model={onnx_models['cameradirection']}",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    if embed_mapper:
        assert onnx_tool.image_mapper is None

    with (
        TableLoader(
            dl2_pt, pointing=True, focal_length_choice="EFFECTIVE"
        ) as loader_pt,
        TableLoader(
            dl2_onnx, pointing=True, focal_length_choice="EFFECTIVE"
        ) as loader_onnx,
    ):
        ev_pt = loader_pt.read_subarray_events(dl2=True)
        ev_onnx = loader_onnx.read_subarray_events(dl2=True)
        for col in [
            "CTLearnClassifier_prediction",
            "CTLearnRegressor_energy",
            "CTLearnCameraReconstructor_alt",
            "CTLearnCameraReconstructor_az",
        ]:
            np.testing.assert_allclose(
                np.asarray(ev_onnx[col]),
                np.asarray(ev_pt[col]),
                rtol=1e-3,
                atol=1e-4,
            )
