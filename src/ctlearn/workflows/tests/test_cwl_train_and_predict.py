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
import tables
from ctapipe.io import TableLoader
from ctapipe.io.hdf5dataformat import DL1_TEL_IMAGES_GROUP, R1_TEL_GROUP

from ctlearn.workflows.tests.utils import run_cwl_workflow


@pytest.mark.cwl_workflow
@pytest.mark.parametrize(
    ("limit", "expected"),
    [(None, [5]), (1, [1, 1, 1, 1, 1]), (2, [2, 2, 1]), (10, [5])],
)
def test_batch_training_data(tmp_path, limit, expected):
    paths = []
    for index in range(5):
        path = tmp_path / f"{index}.h5"
        path.touch()
        paths.append({"class": "File", "path": str(path)})
    job = {"input_files": paths, "max_files_per_merge": limit, "prefix": "signal"}
    workflow = files("ctlearn").joinpath("workflows", "batch_training_data.cwl")
    _, outputs = run_cwl_workflow(tmp_path, workflow, job)
    assert [len(batch) for batch in outputs["batches"]] == expected
    assert [item["basename"] for batch in outputs["batches"] for item in batch] == [
        f"{index}.h5" for index in range(5)
    ]
    assert outputs["output_names"] == [
        f"signal-merged-{index}.dl1.h5" for index in range(len(expected))
    ]
    assert outputs["provenance_names"] == [
        f"signal-merge-{index}.provenance.log" for index in range(len(expected))
    ]


@pytest.mark.cwl_workflow
def test_merge_dl1_multiple_observations(tmp_path, gamma_simtel_path):
    inputs = []
    counts = []
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    for obs_id in (1, 2):
        output = tmp_path / f"gamma-{obs_id}.dl1.h5"
        command = [
            "ctapipe-process",
            f"--input={gamma_simtel_path}",
            f"--output={output}",
            f"--SimTelEventSource.override_obs_id={obs_id}",
            "--SimTelEventSource.focal_length_choice=EQUIVALENT",
            "--DataWriter.write_dl1_images=True",
            "--ProductMetadata.instance={'site_id':'CTAO-South'}",
        ]
        subprocess.run(command, env=env, check=True, capture_output=True, text=True)
        with TableLoader(output, focal_length_choice="EQUIVALENT") as loader:
            counts.append(len(loader.read_subarray_events()))
        inputs.append({"class": "File", "path": str(output)})
    workflow = files("ctlearn").joinpath("workflows", "merge_dl1.cwl")
    outdir, outputs = run_cwl_workflow(
        tmp_path, workflow, {"input_files": inputs, "output_filename": "merged.dl1.h5"}
    )
    assert outputs["provenance_log"]["basename"] == "ctapipe-merge.provenance.log"
    with TableLoader(
        outdir / "merged.dl1.h5", focal_length_choice="EQUIVALENT"
    ) as loader:
        assert len(loader.read_subarray_events()) == sum(counts)

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    config = single_dir / "merge.json"
    config.write_text(json.dumps({"HDF5Merger": {"true_images": False}}))
    outdir, _ = run_cwl_workflow(
        single_dir,
        workflow,
        {
            "input_files": inputs[:1],
            "output_filename": "single.dl1.h5",
            "strategy": "events-single-ob",
            "config": {"class": "File", "path": str(config)},
        },
    )
    with TableLoader(
        outdir / "single.dl1.h5", focal_length_choice="EQUIVALENT"
    ) as loader:
        assert len(loader.read_subarray_events()) == counts[0]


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
        (
            "batch_training_data.cwl",
            {"input_files": [], "prefix": "signal"},
            "Training dataset must not be empty",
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
@pytest.mark.parametrize("limit", [0, -1])
def test_batch_training_data_rejects_nonpositive_limit(tmp_path, limit):
    source = tmp_path / "input.h5"
    source.touch()
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "input_files": [{"class": "File", "path": str(source)}],
                "max_files_per_merge": limit,
                "prefix": "signal",
            }
        )
    )
    with as_file(
        files("ctlearn").joinpath("workflows", "batch_training_data.cwl")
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
    assert "max_files_per_merge must be at least 1" in result.stderr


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


def _write_configs(tmp_path, mode):
    """Write processing, training and prediction configurations for a mode."""
    telescopes = [7, 13, 15, 16, 17, 19] if mode == "mono" else [7, 13, 15]
    process_config = {
        "SimTelEventSource": {"focal_length_choice": "EQUIVALENT"},
        "ProductMetadata": {"instance": {"site_id": "CTAO-South"}},
    }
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
            "subarray_check": "telescopes",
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

    return (
        config_file("processing.json", process_config),
        config_file("training.json", train_config),
        config_file("prediction.json", predict_config),
    )


@pytest.mark.cwl_workflow
def test_process_and_merge_in_chunks(tmp_path, gamma_simtel_path):
    """Each chunk of processed files is merged into its own output."""
    process, _, _ = _write_configs(tmp_path, "mono")
    gamma = {"class": "File", "path": str(gamma_simtel_path)}
    job = {
        "dl0_files": [gamma, gamma],
        "prefix": "signal",
        "processing_config": process,
        "max_files_per_merge": 1,
    }
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        _, outputs = run_cwl_workflow(
            tmp_path, directory / "workflow_process_and_merge.cwl", job
        )
    assert [item["basename"] for item in outputs["dl1"]] == [
        "signal-0.dl1.h5",
        "signal-1.dl1.h5",
    ]
    assert [item["basename"] for item in outputs["merged_dl1"]] == [
        "signal-merged-0.dl1.h5",
        "signal-merged-1.dl1.h5",
    ]
    assert len(outputs["processing_provenance"]) == 2
    assert len(outputs["merge_provenance"]) == 2


@pytest.mark.cwl_workflow
def test_dl0_to_models(tmp_path, gamma_simtel_path, proton_simtel_path):
    """Process, merge and train three models without running prediction."""
    process, train, _ = _write_configs(tmp_path, "stereo")
    job = {
        "signal_training_dl0": [{"class": "File", "path": str(gamma_simtel_path)}],
        "background_training_dl0": [{"class": "File", "path": str(proton_simtel_path)}],
        "processing_config": process,
        "framework": "pytorch",
        "mode": "stereo",
        "type_training_config": [train],
        "energy_training_config": [train],
        "direction_training_config": [train],
    }
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        _, outputs = run_cwl_workflow(
            tmp_path, directory / "workflow_dl0_to_models.cwl", job
        )
    for key in ("type_model", "energy_model", "direction_model"):
        assert outputs[key]["basename"].endswith(".pth")
    assert [item["basename"] for item in outputs["merged_signal_dl1"]] == [
        "signal-merged-0.dl1.h5"
    ]
    assert [item["basename"] for item in outputs["merged_background_dl1"]] == [
        "background-merged-0.dl1.h5"
    ]
    assert not any(key.startswith("test_") for key in outputs)


@pytest.mark.cwl_workflow
@pytest.mark.parametrize("framework", ["keras", "pytorch"])
@pytest.mark.parametrize("mode", ["mono", "stereo"])
def test_train_and_predict(
    tmp_path, gamma_simtel_path, proton_simtel_path, framework, mode
):
    """Run real processing, three model trainings, and predictions for two files."""
    process, train, predict = _write_configs(tmp_path, mode)
    gamma = {"class": "File", "path": str(gamma_simtel_path)}
    proton = {"class": "File", "path": str(proton_simtel_path)}
    # These small fixtures are reused only to exercise the wiring, not to
    # measure model performance on independent test data.
    chunked = framework == "pytorch" and mode == "mono"
    job = {
        "signal_training_dl0": [gamma, gamma] if chunked else [gamma],
        "background_training_dl0": [proton],
        "test_dl0": [gamma, proton],
        "processing_config": process,
        "max_files_per_merge": 1 if chunked else None,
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
        "signal_processing_provenance",
        "merged_signal_dl1",
        "signal_merge_provenance",
    ):
        assert len(outputs[key]) == (2 if chunked else 1)
    for key in (
        "background_dl1",
        "background_processing_provenance",
        "merged_background_dl1",
        "background_merge_provenance",
    ):
        assert len(outputs[key]) == 1
    assert outputs["signal_dl1"][0]["basename"] == "signal-0.dl1.h5"
    assert outputs["background_dl1"][0]["basename"] == "background-0.dl1.h5"
    assert outputs["merged_signal_dl1"][0]["basename"] == "signal-merged-0.dl1.h5"
    if chunked:
        assert outputs["merged_signal_dl1"][1]["basename"] == "signal-merged-1.dl1.h5"
    assert (
        outputs["merged_background_dl1"][0]["basename"] == "background-merged-0.dl1.h5"
    )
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


@pytest.mark.cwl_workflow
@pytest.mark.parametrize("framework", ["keras", "pytorch"])
def test_train_and_predict_waveforms_mono(
    tmp_path, gamma_simtel_path, proton_simtel_path, framework
):
    """Process, merge, train and predict from waveforms in mono mode."""
    process_config = {
        "SimTelEventSource": {
            "focal_length_choice": "EQUIVALENT",
            "allowed_tels": [1, 2],
        },
        "ProductMetadata": {"instance": {"site_id": "CTAO-South"}},
    }
    reader = {
        "sequence_length": 5,
        "focal_length_choice": "EQUIVALENT",
        "subarray_check": "telescopes",
    }
    train_config = {
        "TrainCTLearnModel": {
            "model_type": "SingleCNN",
            "n_epochs": 1,
            "batch_size": 2,
            "dl1dh_reader_type": "DLWaveformReader",
        },
        "DLWaveformReader": reader,
        "TableQualityQuery": {"quality_criteria": []},
    }
    predict_config = {
        "PredictCTLearnModel": {
            "batch_size": 2,
            "dl1dh_reader_type": "DLWaveformReader",
        },
        "DLWaveformReader": {
            "sequence_length": 5,
            "focal_length_choice": "EQUIVALENT",
        },
        "TableQualityQuery": {"quality_criteria": []},
    }

    def config_file(name, config):
        path = tmp_path / name
        path.write_text(json.dumps(config), encoding="utf-8")
        return {"class": "File", "path": str(path)}

    train = config_file("training.json", train_config)
    gamma = {"class": "File", "path": str(gamma_simtel_path)}
    proton = {"class": "File", "path": str(proton_simtel_path)}
    job = {
        "signal_training_dl0": [gamma],
        "background_training_dl0": [proton],
        "test_dl0": [gamma],
        "processing_config": config_file("processing.json", process_config),
        "waveform_flag": True,
        "framework": framework,
        "mode": "mono",
        "type_training_config": [train],
        "energy_training_config": [train],
        "direction_training_config": [train],
        "prediction_config_files": [config_file("prediction.json", predict_config)],
    }
    with as_file(files("ctlearn").joinpath("workflows")) as directory:
        _, outputs = run_cwl_workflow(
            tmp_path, directory / "workflow_train_and_predict.cwl", job
        )

    for key in ("type_model", "energy_model", "direction_model"):
        assert outputs[key]["basename"].endswith(
            ".keras" if framework == "keras" else ".pth"
        )
    for key in ("signal_dl1", "merged_signal_dl1", "merged_background_dl1"):
        for item in outputs[key]:
            path = Path(url2pathname(urlparse(item["location"]).path))
            with tables.open_file(path) as file:
                assert R1_TEL_GROUP in file.root
                assert DL1_TEL_IMAGES_GROUP in file.root
    path = Path(url2pathname(urlparse(outputs["test_dl2"][0]["location"]).path))
    with TableLoader(path, pointing=True, focal_length_choice="EQUIVALENT") as loader:
        events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(events) > 0
        for column in (
            "CTLearnClassifier_prediction",
            "CTLearnRegressor_energy",
            "CTLearnCameraReconstructor_alt",
            "CTLearnCameraReconstructor_az",
        ):
            assert column in events.colnames
            assert np.isfinite(events[column][0])


@pytest.mark.cwl_workflow
@pytest.mark.parametrize(
    ("mode", "waveform_flag"),
    [("mono", True), ("mono", False), ("stereo", False)],
)
def test_validate_data_mode(tmp_path, mode, waveform_flag):
    workflow = files("ctlearn").joinpath("workflows", "validate_data_mode.cwl")
    _, outputs = run_cwl_workflow(
        tmp_path, workflow, {"mode": mode, "waveform_flag": waveform_flag}
    )
    assert outputs == {
        "validated_mode": mode,
        "validated_waveform_flag": waveform_flag,
    }


@pytest.mark.cwl_workflow
def test_validate_data_mode_rejects_stereo_waveforms(tmp_path):
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"mode": "stereo", "waveform_flag": True}))
    with as_file(
        files("ctlearn").joinpath("workflows", "validate_data_mode.cwl")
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
    assert "R1 waveforms are only supported in mono mode" in result.stderr


@pytest.mark.cwl_workflow
def test_validate_data_mode_defaults_to_images(tmp_path):
    workflow = files("ctlearn").joinpath("workflows", "validate_data_mode.cwl")
    _, outputs = run_cwl_workflow(tmp_path, workflow, {"mode": "stereo"})
    assert outputs == {"validated_mode": "stereo", "validated_waveform_flag": False}
