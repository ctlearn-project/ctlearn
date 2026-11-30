"""Exercise the full CTLearn processing, training and prediction workflow."""

import json
import os
import subprocess
import sys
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
def test_prepare_training_data_handles_duplicate_filenames(tmp_path):
    """Files with identical basenames are staged separately without data loss."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    third = tmp_path / "third"
    first.mkdir()
    second.mkdir()
    third.mkdir()
    (first / "same.h5").write_text("first", encoding="utf-8")
    (second / "same.h5").write_text("second", encoding="utf-8")
    (third / "same.h5").write_text("background", encoding="utf-8")
    job = {
        "signal": [
            {"class": "File", "path": str(first / "same.h5")},
            {"class": "File", "path": str(second / "same.h5")},
        ],
        "background": [{"class": "File", "path": str(third / "same.h5")}],
    }
    workflow = files("ctlearn").joinpath("workflows", "prepare_training_data.cwl")
    outdir, outputs = run_cwl_workflow(tmp_path, workflow, job)
    assert outputs["signal_directory"]["class"] == "Directory"
    assert (outdir / "signal" / "0.dl1.h5").read_text() == "first"
    assert (outdir / "signal" / "1.dl1.h5").read_text() == "second"
    assert (outdir / "background" / "0.dl1.h5").read_text() == "background"


@pytest.mark.cwl_workflow
@pytest.mark.parametrize(
    ("tool", "job", "message"),
    [
        (
            "prepare_training_data.cwl",
            {"signal": [], "background": []},
            "Signal and background training datasets must not be empty",
        ),
        (
            "dataset_output_names.cwl",
            {"input_files": []},
            "Input dataset must not be empty",
        ),
    ],
)
def test_empty_datasets_fail(tmp_path, tool, job, message):
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    with as_file(files("ctlearn").joinpath("workflows", tool)) as workflow:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "cwltool.main",
                "--no-container",
                str(workflow),
                str(job_file),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    assert result.returncode != 0
    assert message in result.stderr


@pytest.mark.cwl_workflow
def test_prepare_training_data_rejects_repeated_locations(tmp_path):
    source = tmp_path / "input.h5"
    source.write_text("data", encoding="utf-8")
    file = {"class": "File", "path": str(source)}
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"signal": [file], "background": [file]}))
    with as_file(
        files("ctlearn").joinpath("workflows", "prepare_training_data.cwl")
    ) as tool:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "cwltool.main",
                "--no-container",
                str(tool),
                str(job),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode != 0
    assert "Each training file must have a distinct location" in result.stderr


@pytest.mark.cwl_workflow
@pytest.mark.parametrize("framework", ["keras", "pytorch"])
@pytest.mark.parametrize("mode", ["mono", "stereo"])
def test_train_and_predict(
    tmp_path, gamma_simtel_path, proton_simtel_path, framework, mode
):
    """Run real processing, three model trainings, and predictions for two files."""
    telescopes = [7, 13, 15, 16, 17, 19] if mode == "mono" else [7, 13, 15]
    process_config = {"SimTelEventSource": {"focal_length_choice": "EQUIVALENT"}}
    if _ProductMetadata is not None:
        process_config["ProductMetadata"] = {"instance": {"site_id": "CTAO-South"}}
    train_config = {
        "TrainCTLearnModel": {
            "model_type": "SingleCNN",
            "n_epochs": 1,
            "batch_size": 2,
            "stack_telescope_images": mode == "stereo",
        },
        "DLImageReader": {
            "mode": mode,
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": telescopes,
            "enforce_subarray_equality": False,
            "image_mapper_type": "OversamplingMapper",
        },
        "TableQualityQuery": {"quality_criteria": []},
    }
    predict_config = {
        "PredictCTLearnModel": {
            "batch_size": 1,
            "stack_telescope_images": mode == "stereo",
        },
        "DLImageReader": {
            "mode": mode,
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": telescopes,
            "image_mapper_type": "OversamplingMapper",
        },
        "TableQualityQuery": {"quality_criteria": []},
    }

    def config_file(name, config):
        path = tmp_path / name
        path.write_text(json.dumps(config), encoding="utf-8")
        return {"class": "File", "path": str(path)}

    process = config_file("processing.json", process_config)
    train = config_file("training.json", train_config)
    predict = config_file("prediction.json", predict_config)
    gamma = {"class": "File", "path": str(gamma_simtel_path)}
    proton = {"class": "File", "path": str(proton_simtel_path)}
    # These small fixtures are reused only to exercise the wiring, not to
    # measure model performance on independent test data.
    job = {
        "signal_training_dl0": [gamma],
        "background_training_dl0": [proton],
        "test_dl0": [gamma, proton],
        "processing_config": process,
        "framework": framework,
        "mode": mode,
        "type_training_config": [train],
        "energy_training_config": [train],
        "direction_training_config": [train],
        "prediction_config_files": [predict],
    }
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        _, outputs = run_cwl_workflow(
            tmp_path, directory / "workflow_train_and_predict.cwl", job
        )

    for key in ("type_model", "energy_model", "direction_model"):
        assert outputs[key]["basename"].endswith(
            ".keras" if framework == "keras" else ".pth"
        )
        assert Path(url2pathname(urlparse(outputs[key]["location"]).path)).is_file()
    for key in ("type_training", "energy_training", "direction_training"):
        assert outputs[key]["class"] == "Directory"
    for key in (
        "signal_dl1",
        "background_dl1",
        "signal_processing_provenance",
        "background_processing_provenance",
    ):
        assert len(outputs[key]) == 1
    assert outputs["signal_dl1"][0]["basename"] == "signal-0.dl1.h5"
    assert outputs["background_dl1"][0]["basename"] == "background-0.dl1.h5"
    for key in (
        "test_dl1",
        "test_dl2",
        "test_processing_provenance",
        "test_prediction_provenance",
    ):
        assert len(outputs[key]) == 2
        assert all(item is not None for item in outputs[key])
    assert [item["basename"] for item in outputs["test_dl2"]] == [
        "test-0.dl2.h5",
        "test-1.dl2.h5",
    ]
    direction = (
        "CTLearnCameraReconstructor" if mode == "mono" else "CTLearnSkyReconstructor"
    )
    for output in outputs["test_dl2"]:
        path = Path(url2pathname(urlparse(output["location"]).path))
        with TableLoader(
            path, pointing=True, focal_length_choice="EQUIVALENT"
        ) as loader:
            events = loader.read_subarray_events(start=0, stop=2, dl2=True)
            assert len(events) > 0
            for column in (
                "CTLearnClassifier_prediction",
                "CTLearnRegressor_energy",
                f"{direction}_alt",
                f"{direction}_az",
            ):
                assert column in events.colnames
                assert np.isfinite(events[column][0])
