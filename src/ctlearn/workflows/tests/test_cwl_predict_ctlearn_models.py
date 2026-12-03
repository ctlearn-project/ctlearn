"""Test the CTLearn prediction CWL tool using trained models and real data."""

import json
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pytest
from ctapipe.io import TableLoader, read_table
from ctapipe.io.hdf5dataformat import DL1_SUBARRAY_GROUP

from ctlearn.workflows.tests.utils import run_cwl_workflow

PREDICTION_WORKFLOW = files("ctlearn").joinpath(
    "workflows", "predict_ctlearn_models.cwl"
)


@pytest.mark.cwl_workflow
@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize(
    ("mode", "input_fixture", "telescope_type", "telescopes", "mapper"),
    [
        (
            "mono",
            "dl1_gamma_file",
            "MST",
            [7, 13, 15, 16, 17, 19],
            "OversamplingMapper",
        ),
        (
            "mono",
            "dl1_obs_mock_file",
            "MST",
            [7, 13, 15, 16, 17, 19],
            "OversamplingMapper",
        ),
        ("mono", "dl1_gamma_tel2_file", "LST", [2], "BilinearMapper"),
        ("stereo", "dl1_gamma_file", "MST", [7, 13, 15], "OversamplingMapper"),
        ("stereo", "dl1_obs_mock_file", "MST", [7, 13, 15], "OversamplingMapper"),
    ],
)
def test_cwl_predict_dl1(
    tmp_path,
    request,
    framework,
    mode,
    input_fixture,
    telescope_type,
    telescopes,
    mapper,
):
    """Predict all tasks from DL1 data using the existing trained model fixtures."""
    models = request.getfixturevalue(f"ctlearn_trained_dl1_{mode}_models")
    direction = "cameradirection" if mode == "mono" else "skydirection"
    config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "dl1_features": True,
            "stack_telescope_images": mode == "stereo",
        },
        "DLImageReader": {
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": telescopes,
            "mode": mode,
            "image_mapper_type": mapper,
        },
        "HDF5Merger": {"dl1_images": False, "true_images": False},
    }
    config_file = tmp_path / "predict.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    job = {
        "mode": mode,
        "input_file": {
            "class": "File",
            "path": str(request.getfixturevalue(input_fixture)),
        },
        "config_files": [{"class": "File", "path": str(config_file)}],
        "output_filename": "prediction.dl2.h5",
        **{
            f"{task}_model": {
                "class": "File",
                "path": str(models[f"{framework}_{telescope_type}_{task}"]),
            }
            for task in ("type", "energy", direction)
        },
    }
    outdir, outputs = run_cwl_workflow(tmp_path, PREDICTION_WORKFLOW, job)
    location = urlparse(outputs["dl2_file"]["location"])
    assert location.scheme == "file"
    output_file = Path(url2pathname(location.path))
    assert output_file == outdir / "prediction.dl2.h5"
    assert output_file.is_file()
    assert (
        outputs["provenance_log"]["basename"] == "ctlearn-predict-model.provenance.log"
    )

    direction_prefix = (
        "CTLearnCameraReconstructor" if mode == "mono" else "CTLearnSkyReconstructor"
    )
    columns = [
        "event_id",
        "obs_id",
        "CTLearnClassifier_prediction",
        "CTLearnRegressor_energy",
        f"{direction_prefix}_alt",
        f"{direction_prefix}_az",
    ]
    if input_fixture != "dl1_obs_mock_file":
        columns.extend(["true_energy", "true_alt", "true_az"])
    with TableLoader(
        output_file, pointing=True, focal_length_choice="EQUIVALENT"
    ) as loader:
        events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(events) > 0
        for column in columns:
            assert column in events.colnames
            assert np.isfinite(events[column][0])
        tel_events = loader.read_telescope_events_by_id(
            telescopes=telescopes, dl1_parameters=True, dl2=True
        )
        for tel_id in telescopes:
            assert len(tel_events[tel_id]) > 0

    if mode == "stereo":
        features = read_table(output_file, f"{DL1_SUBARRAY_GROUP}/features/CTLearn")
        assert len(features) > 0
        for name in ("particletype", "energy", "geometry"):
            assert f"CTLearn_{name}_feature_vectors" in features.colnames


@pytest.mark.cwl_workflow
@pytest.mark.verifies_usecase("DPPS-UC-130-1.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_cwl_predict_r1_mono(
    tmp_path, ctlearn_trained_r1_mono_models, r1_gamma_file, framework
):
    """Predict from R1 waveforms with the same models as the prediction tests."""
    config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "dl1dh_reader_type": "DLWaveformReader",
        },
        "DLWaveformReader": {
            "sequence_length": 5,
            "focal_length_choice": "EQUIVALENT",
        },
        "HDF5Merger": {"r1_waveforms": False},
    }
    config_file = tmp_path / "predict.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    job = {
        "mode": "mono",
        "input_file": {"class": "File", "path": str(r1_gamma_file)},
        "config_files": [{"class": "File", "path": str(config_file)}],
        **{
            f"{task}_model": {
                "class": "File",
                "path": str(ctlearn_trained_r1_mono_models[f"{framework}_LST_{task}"]),
            }
            for task in ("type", "energy", "cameradirection")
        },
    }
    outdir, outputs = run_cwl_workflow(tmp_path, PREDICTION_WORKFLOW, job)
    assert outputs["dl2_file"]["basename"] == "output.dl2.h5"
    with TableLoader(
        outdir / "output.dl2.h5", pointing=True, focal_length_choice="EQUIVALENT"
    ) as loader:
        events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(events) > 0
        for column in (
            "CTLearnClassifier_prediction",
            "CTLearnRegressor_energy",
            "CTLearnCameraReconstructor_alt",
        ):
            assert column in events.colnames
            assert np.isfinite(events[column][0])


@pytest.mark.cwl_workflow
def test_cwl_predict_dl1_overwrite_flag(
    tmp_path, ctlearn_trained_dl1_mono_models, dl1_gamma_file
):
    """Ensure the optional overwrite boolean input is accepted by the prediction CWL."""
    telescopes = [7, 13, 15, 16, 17, 19]
    config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "stack_telescope_images": False,
        },
        "DLImageReader": {
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": telescopes,
            "mode": "mono",
            "image_mapper_type": "OversamplingMapper",
        },
        "HDF5Merger": {"dl1_images": False, "true_images": False},
    }
    config_file = tmp_path / "predict.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    job = {
        "mode": "mono",
        "input_file": {"class": "File", "path": str(dl1_gamma_file)},
        "config_files": [{"class": "File", "path": str(config_file)}],
        "output_filename": "prediction_overwrite.dl2.h5",
        "overwrite": True,
        "energy_model": {
            "class": "File",
            "path": str(ctlearn_trained_dl1_mono_models["PyTorch_MST_energy"]),
        },
    }
    outdir, outputs = run_cwl_workflow(tmp_path, PREDICTION_WORKFLOW, job)
    output_file = outdir / "prediction_overwrite.dl2.h5"
    assert outputs["dl2_file"]["basename"] == "prediction_overwrite.dl2.h5"
    assert output_file.is_file()
    provenance = json.loads(
        (outdir / "ctlearn-predict-model.provenance.log").read_text(encoding="utf-8")
    )
    assert any(
        "--overwrite" in entry.get("arguments", [])
        or "--overwrite" in json.dumps(entry)
        for entry in provenance
    )
