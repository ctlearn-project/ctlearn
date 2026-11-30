"""Test the complete DL0-to-DL2 CTLearn workflow."""

import json
from importlib.resources import as_file, files
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pytest
from ctapipe.io import TableLoader

from ctlearn.conftest import _ProductMetadata
from ctlearn.workflows.tests.utils import run_cwl_workflow


@pytest.mark.cwl_workflow
@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.1")
@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("mode", ["mono", "stereo"])
def test_dl0_to_dl2(tmp_path, request, gamma_simtel_path, framework, mode):
    """Process simulated data and predict with the existing trained models."""
    models = request.getfixturevalue(f"ctlearn_trained_dl1_{mode}_models")
    telescopes = [7, 13, 15, 16, 17, 19] if mode == "mono" else [7, 13, 15]
    direction = "cameradirection" if mode == "mono" else "skydirection"
    processing_config = {
        "SimTelEventSource": {"focal_length_choice": "EQUIVALENT"},
    }
    if _ProductMetadata is not None:
        processing_config["ProductMetadata"] = {"instance": {"site_id": "CTAO-South"}}
    prediction_config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "stack_telescope_images": mode == "stereo",
        },
        "DLImageReader": {
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": telescopes,
            "mode": mode,
            "image_mapper_type": "OversamplingMapper",
        },
    }
    process_file = tmp_path / "process.json"
    process_file.write_text(json.dumps(processing_config), encoding="utf-8")
    prediction_file = tmp_path / "predict.json"
    prediction_file.write_text(json.dumps(prediction_config), encoding="utf-8")
    job = {
        "dl0": {"class": "File", "path": str(gamma_simtel_path)},
        "processing_config": {"class": "File", "path": str(process_file)},
        "mode": mode,
        "prediction_config_files": [{"class": "File", "path": str(prediction_file)}],
        "dl1_filename": "gamma.dl1.h5",
        "dl2_filename": "gamma.dl2.h5",
        **{
            f"{task}_model": {
                "class": "File",
                "path": str(models[f"{framework}_MST_{task}"]),
            }
            for task in ("type", "energy", direction)
        },
    }
    workflow_directory = files("ctlearn").joinpath("workflows")
    with as_file(workflow_directory) as directory:
        outdir, outputs = run_cwl_workflow(
            tmp_path, directory / "workflow_dl0_to_dl2.cwl", job
        )

    for key, name in (
        ("dl1", "gamma.dl1.h5"),
        ("dl2", "gamma.dl2.h5"),
        ("processing_provenance_log", "ctapipe-process.provenance.log"),
        ("prediction_provenance_log", "ctlearn-predict-model.provenance.log"),
    ):
        location = urlparse(outputs[key]["location"])
        assert location.scheme == "file"
        assert Path(url2pathname(location.path)) == outdir / name
        assert (outdir / name).is_file()

    with TableLoader(
        outdir / "gamma.dl1.h5", focal_length_choice="EQUIVALENT"
    ) as loader:
        events = loader.read_telescope_events_by_id(
            telescopes=telescopes, dl1_parameters=True
        )
        assert all(len(events[tel_id]) > 0 for tel_id in telescopes)

    direction_prefix = (
        "CTLearnCameraReconstructor" if mode == "mono" else "CTLearnSkyReconstructor"
    )
    with TableLoader(
        outdir / "gamma.dl2.h5", pointing=True, focal_length_choice="EQUIVALENT"
    ) as loader:
        events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(events) > 0
        for column in (
            "CTLearnClassifier_prediction",
            "CTLearnRegressor_energy",
            f"{direction_prefix}_alt",
            f"{direction_prefix}_az",
        ):
            assert column in events.colnames
            assert np.isfinite(events[column][0])
