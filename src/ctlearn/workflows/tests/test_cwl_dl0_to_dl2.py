"""Test the complete DL0-to-DL2 CTLearn workflow."""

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
import tables
from ctapipe.io import TableLoader
from ctapipe.io.hdf5dataformat import DL1_TEL_IMAGES_GROUP, R1_TEL_GROUP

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
        "ProductMetadata": {"instance": {"site_id": "CTAO-South"}},
    }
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


@pytest.mark.cwl_workflow
@pytest.mark.verifies_usecase("DPPS-UC-130-1.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_dl0_to_dl2_waveforms_mono(
    tmp_path, ctlearn_trained_r1_mono_models, gamma_simtel_path, framework
):
    """Process waveforms and predict with the existing trained models."""
    processing_config = {
        "SimTelEventSource": {
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": [1, 2],
        },
        "ProductMetadata": {"instance": {"site_id": "CTAO-South"}},
    }
    prediction_config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "dl1dh_reader_type": "DLWaveformReader",
        },
        "DLWaveformReader": {
            "sequence_length": 5,
            "focal_length_choice": "EQUIVALENT",
        },
    }
    process_file = tmp_path / "process.json"
    process_file.write_text(json.dumps(processing_config), encoding="utf-8")
    prediction_file = tmp_path / "predict.json"
    prediction_file.write_text(json.dumps(prediction_config), encoding="utf-8")
    job = {
        "dl0": {"class": "File", "path": str(gamma_simtel_path)},
        "processing_config": {"class": "File", "path": str(process_file)},
        "waveform_flag": True,
        "mode": "mono",
        "prediction_config_files": [{"class": "File", "path": str(prediction_file)}],
        "dl1_filename": "gamma.dl1.h5",
        "dl2_filename": "gamma.dl2.h5",
        **{
            f"{task}_model": {
                "class": "File",
                "path": str(ctlearn_trained_r1_mono_models[f"{framework}_LST_{task}"]),
            }
            for task in ("type", "energy", "cameradirection")
        },
    }
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        outdir, _ = run_cwl_workflow(
            tmp_path, directory / "workflow_dl0_to_dl2.cwl", job
        )

    with tables.open_file(outdir / "gamma.dl1.h5") as file:
        assert R1_TEL_GROUP in file.root
        assert DL1_TEL_IMAGES_GROUP in file.root
    with TableLoader(
        outdir / "gamma.dl2.h5", pointing=True, focal_length_choice="EQUIVALENT"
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
def test_dl0_to_dl2_rejects_stereo_waveforms(tmp_path, gamma_simtel_path):
    """Waveforms are mono-only; the check fails before any data is processed."""
    job = {
        "dl0": {"class": "File", "path": str(gamma_simtel_path)},
        "waveform_flag": True,
        "mode": "stereo",
    }
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "cwltool.main",
                "--no-container",
                "--outdir",
                str(tmp_path / "results"),
                str(directory / "workflow_dl0_to_dl2.cwl"),
                str(job_file),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    assert result.returncode != 0
    assert "R1 waveforms are only supported in mono mode" in result.stderr
    assert "ctapipe-process" not in result.stderr
