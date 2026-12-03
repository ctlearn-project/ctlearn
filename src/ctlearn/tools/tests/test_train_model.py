import importlib
import json
import logging
import shutil
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from ctapipe.core import run_tool
from ctapipe.core.provenance import Provenance
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import NoneDefaultNotAllowedWarning, TraitError
from traitlets.config.loader import Config

import ctlearn.tools as ctlearn_tools
from ctlearn.conftest import MODEL_FILE_FORMATS, TRAINING_TOOLS
from ctlearn.tools.keras.train_model import LoggingModelCheckpoint


def _make_setup_tool(tmp_path, monkeypatch, reader):
    """Create a concrete training tool with a mocked data reader."""
    tool = TRAINING_TOOLS["Keras"]()
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "signal.h5").touch()
    tool.input_dir_signal = input_dir
    tool.file_pattern_signal = ["*.h5"]
    tool.output_dir = tmp_path / "output"
    tool.reco_tasks = ["energy"]
    tool.batch_size = 2

    monkeypatch.setattr(
        "ctlearn.tools.train_model.DLDataReader.from_name",
        lambda *args, **kwargs: reader,
    )
    monkeypatch.setattr(tool, "setup_framework", lambda: None)
    return tool


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("model", ["SingleCNN", "ResNet", "LoadedModel"])
@pytest.mark.parametrize(
    "reco_task",
    [
        pytest.param("energy", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.1")),
        pytest.param("type", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.2")),
        pytest.param(
            "cameradirection", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.3")
        ),
        pytest.param(
            "skydirection", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.3")
        ),
    ],
)
def test_train_ctlearn_models_with_dl1_mono_data(
    framework,
    model,
    reco_task,
    dl1_gamma_file,
    dl1_proton_file,
    ctlearn_trained_dl1_mono_models,
    tmp_path,
):
    """
    Test training CTLearn model using the DL1 gamma and proton files for all reconstruction tasks.
    Each test run gets its own isolated temp directories.
    """
    # Restrict to MST array
    telescope_type = "MST"
    allowed_tels = [7, 13, 15, 16, 17, 19]
    # Temporary directories for signal and background
    signal_dir = tmp_path / "gamma_dl1"
    signal_dir.mkdir(parents=True, exist_ok=True)
    background_dir = tmp_path / "proton_dl1"
    background_dir.mkdir(parents=True, exist_ok=True)
    # Hardcopy DL1 gamma file to the signal directory
    shutil.copy(dl1_gamma_file, signal_dir)
    # Hardcopy DL1 proton file to the background directory
    shutil.copy(dl1_proton_file, background_dir)
    # Hardcopy the trained models to the model directory
    if model == "LoadedModel":
        model_dir = tmp_path / "pretrained_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        key = f"{framework}_{telescope_type}_{reco_task}"
        shutil.copy(
            ctlearn_trained_dl1_mono_models[key],
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}",
        )
        model_file = (
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}"
        )
        assert model_file.exists(), (
            f"Trained {framework} mono model file not found for {key}"
        )
    # Output directory for trained model
    output_dir = tmp_path / f"ctlearn_{framework}_{model}_{reco_task}"
    # Build command-line arguments
    argv = [
        f"--signal={signal_dir}",
        "--pattern-signal=*.dl1.h5",
        f"--output={output_dir}",
        f"--reco={reco_task}",
        "--TrainCTLearnModel.n_epochs=2",
        "--TrainCTLearnModel.batch_size=4",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        f"--DLImageReader.allowed_tels={allowed_tels}",
    ]
    # Include background only for classification task
    if reco_task == "type":
        argv.extend(
            [
                f"--background={background_dir}",
                "--pattern-background=*.dl1.h5",
                "--DLImageReader.subarray_check=telescopes",
            ]
        )
    argv.append(f"--TrainCTLearnModel.model_type={model}")
    if model == "LoadedModel":
        argv.append(f"--LoadedModel.load_model_from={model_file}")
    Provenance().clear()
    assert run_tool(TRAINING_TOOLS[framework](), argv=argv, cwd=tmp_path) == 0
    # --- Additional checks ---
    # Check that the trained model exists
    model_file = output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"
    assert model_file.exists(), f"Trained model file not found for {reco_task}"
    # Check training_log.csv exists
    log_file = output_dir / "training_log.csv"
    assert log_file.exists(), f"Training log file not found for {reco_task}"
    # Check that the provenance log was written to the output directory
    tool_name = TRAINING_TOOLS[framework].name
    provenance_file = output_dir / f"{tool_name}.provenance.log"
    assert provenance_file.exists(), f"Provenance log not found in {output_dir}"
    provenance = json.loads(provenance_file.read_text())
    assert len(provenance) == 1
    assert provenance[0]["activity_name"] == tool_name
    # Check that the serialized tool configuration is present and readable.
    config_file = output_dir / "config.json"
    assert config_file.exists(), f"Configuration file not found in {output_dir}"
    config = json.loads(config_file.read_text())
    assert "TrainCTLearnModel" in config
    # Read CSV and verify number of epochs
    log_df = pd.read_csv(log_file)
    num_epochs_logged = log_df.shape[0]
    assert num_epochs_logged == 2, (
        f"Expected two epochs, found {num_epochs_logged} for {reco_task}"
    )
    # Check that val_loss column exists
    assert "val_loss" in log_df.columns, (
        f"'val_loss' column missing in training_log.csv for {reco_task}"
    )
    val_loss = log_df["val_loss"].dropna()
    assert not val_loss.empty, f"'val_loss' column is empty for {reco_task}"
    max_val_loss = 5.5 if reco_task == "skydirection" else 2.5
    assert ((val_loss >= 0.0) & (val_loss <= max_val_loss)).all(), (
        f"'val_loss' values out of range [0.0, {max_val_loss}] for {reco_task}: "
        f"{val_loss.tolist()}"
    )
    # Check that the event file for TensorBoard is created for train and validation
    for subfolder in ["train", "validation"]:
        subfolder_path = output_dir / subfolder
        assert subfolder_path.is_dir(), (
            f"TensorBoard '{subfolder}' directory missing in {output_dir}"
        )
        # Check that at least one file starting with 'events.out.tfevents.' exists
        event_files = [
            f
            for f in subfolder_path.iterdir()
            if f.is_file() and f.name.startswith("events.out.tfevents.")
        ]
        assert event_files, (
            f"No TensorBoard event file starting with 'events.out.tfevents.' "
            f"found in {subfolder_path}"
        )


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize(
    "reco_task",
    [
        pytest.param("energy", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.1")),
        pytest.param("type", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.2")),
        pytest.param(
            "cameradirection", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.3")
        ),
        pytest.param(
            "skydirection", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.3")
        ),
    ],
)
def test_train_ctlearn_models_with_r1_mono_data(
    framework,
    reco_task,
    r1_gamma_file,
    r1_proton_file,
    ctlearn_trained_r1_mono_models,
    tmp_path,
):
    """
    Test training CTLearn model using R1 waveform data with LST telescopes.
    Tests DLWaveformReader for R1 data processing.
    """
    # Restrict to LST array for R1 tests
    telescope_type = "LST"
    allowed_tels = [1, 2]
    # Temporary directories for signal and background
    signal_dir = tmp_path / "gamma_r1"
    signal_dir.mkdir(parents=True, exist_ok=True)
    background_dir = tmp_path / "proton_r1"
    background_dir.mkdir(parents=True, exist_ok=True)
    # Hardcopy R1 gamma file to the signal directory
    shutil.copy(r1_gamma_file, signal_dir)
    # Hardcopy R1 proton file to the background directory
    shutil.copy(r1_proton_file, background_dir)
    # Hardcopy the trained models to the model directory
    model_dir = tmp_path / "pretrained_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    key = f"{framework}_{telescope_type}_{reco_task}"
    shutil.copy(
        ctlearn_trained_r1_mono_models[key],
        model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}",
    )
    model_file = model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}"
    assert model_file.exists(), (
        f"Trained {framework} mono model file not found for R1 {key}"
    )
    # Output directory for trained model
    output_dir = tmp_path / f"ctlearn_r1_{framework}_{reco_task}"
    # Build command-line arguments
    argv = [
        f"--signal={signal_dir}",
        "--pattern-signal=*.r1.h5",
        f"--output={output_dir}",
        f"--reco={reco_task}",
        "--TrainCTLearnModel.n_epochs=1",
        "--TrainCTLearnModel.batch_size=2",
        "--TrainCTLearnModel.dl1dh_reader_type=DLWaveformReader",
        "--DLWaveformReader.sequence_length=5",
        "--DLWaveformReader.focal_length_choice=EQUIVALENT",
        f"--DLWaveformReader.allowed_tels={allowed_tels}",
    ]
    # Include background only for classification task
    if reco_task == "type":
        argv.extend(
            [
                f"--background={background_dir}",
                "--pattern-background=*.r1.h5",
                "--DLWaveformReader.subarray_check=telescopes",
            ]
        )
    argv.append("--TrainCTLearnModel.model_type=SingleCNN")
    Provenance().clear()
    config = Config({"TableQualityQuery": {"quality_criteria": []}})
    assert (
        run_tool(TRAINING_TOOLS[framework](config=config), argv=argv, cwd=tmp_path) == 0
    )
    # --- Additional checks ---
    # Check that the trained model exists
    model_file = output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"
    assert model_file.exists(), f"Trained R1 model file not found for {reco_task}"
    # Check training_log.csv exists
    log_file = output_dir / "training_log.csv"
    assert log_file.exists(), f"Training log file not found for R1 {reco_task}"
    # Check that the provenance log was written to the output directory
    tool_name = TRAINING_TOOLS[framework].name
    provenance_file = output_dir / f"{tool_name}.provenance.log"
    assert provenance_file.exists(), f"Provenance log not found in {output_dir}"
    provenance = json.loads(provenance_file.read_text())
    assert len(provenance) == 1
    assert provenance[0]["activity_name"] == tool_name
    # Check that the serialized tool configuration is present and readable.
    config_file = output_dir / "config.json"
    assert config_file.exists(), f"Configuration file not found in {output_dir}"
    config = json.loads(config_file.read_text())
    assert "TrainCTLearnModel" in config
    # Verify DLWaveformReader configuration is in config
    assert "DLWaveformReader" in config
    # Read CSV and verify number of epochs
    log_df = pd.read_csv(log_file)
    num_epochs_logged = log_df.shape[0]
    assert num_epochs_logged == 1, (
        f"Expected one epoch for R1 test, found {num_epochs_logged} for {reco_task}"
    )
    # Check that val_loss column exists
    assert "val_loss" in log_df.columns, (
        f"'val_loss' column missing in training_log.csv for R1 {reco_task}"
    )
    val_loss = log_df["val_loss"].dropna()
    assert not val_loss.empty, f"'val_loss' column is empty for R1 {reco_task}"
    max_val_loss = 5.5 if reco_task == "skydirection" else 2.5
    assert ((val_loss >= 0.0) & (val_loss <= max_val_loss)).all(), (
        f"'val_loss' values out of range [0.0, {max_val_loss}] for R1 {reco_task}: "
        f"{val_loss.tolist()}"
    )
    # Check that the event file for TensorBoard is created for train and validation
    for subfolder in ["train", "validation"]:
        subfolder_path = output_dir / subfolder
        assert subfolder_path.is_dir(), (
            f"TensorBoard '{subfolder}' directory missing in {output_dir} for R1"
        )
        # Check that at least one file starting with 'events.out.tfevents.' exists
        event_files = [
            f
            for f in subfolder_path.iterdir()
            if f.is_file() and f.name.startswith("events.out.tfevents.")
        ]
        assert event_files, (
            f"No TensorBoard event file starting with 'events.out.tfevents.' "
            f"found in {subfolder_path} for R1"
        )


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize(
    "reco_task",
    [
        pytest.param("energy", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.1")),
        pytest.param("type", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.2")),
        pytest.param(
            "skydirection", marks=pytest.mark.verifies_usecase("DPPS-UC-130-1.3.3")
        ),
    ],
)
def test_train_ctlearn_models_with_dl1_stereo_data(
    framework, reco_task, dl1_gamma_file, tmp_path, request
):
    """Train a stereo model using stacked DL1 images from three MSTs."""
    signal_dir = tmp_path / "gamma_dl1"
    signal_dir.mkdir()
    shutil.copy(dl1_gamma_file, signal_dir)
    output_dir = tmp_path / "stereo_model"
    config = Config({"TableQualityQuery": {"quality_criteria": []}})
    tool = TRAINING_TOOLS[framework](config=config)
    argv = [
        f"--signal={signal_dir}",
        "--pattern-signal=*.dl1.h5",
        f"--output={output_dir}",
        f"--reco={reco_task}",
        "--TrainCTLearnModel.model_type=SingleCNN",
        "--TrainCTLearnModel.n_epochs=1",
        "--TrainCTLearnModel.batch_size=2",
        "--TrainCTLearnModel.stack_telescope_images=True",
        "--DLImageReader.mode=stereo",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--DLImageReader.allowed_tels=[7, 13, 15]",
    ]
    if reco_task == "type":
        background_dir = tmp_path / "proton_dl1"
        background_dir.mkdir()
        shutil.copy(request.getfixturevalue("dl1_proton_file"), background_dir)
        argv.extend(
            [
                f"--background={background_dir}",
                "--pattern-background=*.dl1.h5",
                "--DLImageReader.subarray_check=telescopes",
            ]
        )

    Provenance().clear()
    assert run_tool(tool, argv=argv, cwd=tmp_path) == 0
    assert tool.dl1dh_reader.mode == "stereo"
    assert tool.stack_telescope_images
    assert (output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}").is_file()
    provenance = json.loads((output_dir / f"{tool.name}.provenance.log").read_text())
    assert len(provenance) == 1
    assert provenance[0]["activity_name"] == tool.name
    saved_config = json.loads((output_dir / "config.json").read_text())
    assert saved_config["TrainCTLearnModel"]["stack_telescope_images"] is True
    assert saved_config["DLImageReader"]["mode"] == "stereo"
    log_df = pd.read_csv(output_dir / "training_log.csv")
    assert len(log_df) == 1
    assert "val_loss" in log_df.columns
    val_loss = log_df["val_loss"].dropna()
    assert not val_loss.empty
    max_val_loss = 5.5 if reco_task == "skydirection" else 2.5
    assert ((val_loss >= 0.0) & (val_loss <= max_val_loss)).all(), (
        f"'val_loss' values out of range [0.0, {max_val_loss}] for {reco_task}: "
        f"{val_loss.tolist()}"
    )
    for subfolder in ("train", "validation"):
        assert list((output_dir / subfolder).glob("events.out.tfevents.*"))


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("save_best_validation_only", [True, False])
def test_train_model_different_options(
    framework, save_best_validation_only, dl1_gamma_file, tmp_path
):
    signal_dir = tmp_path / "gamma_dl1"
    signal_dir.mkdir()
    shutil.copy(dl1_gamma_file, signal_dir)
    output_dir = tmp_path / "trained_model"
    model_path = tmp_path / f"custom_model.{MODEL_FILE_FORMATS[framework]}"
    train_log = tmp_path / "custom_train.tfevents"
    val_log = tmp_path / "custom_val.tfevents"
    csv_summary = tmp_path / "custom_summary.csv"
    early_stopping = {
        "monitor": "val_loss",
        "patience": 0,
        "verbose": 1,
        "restore_best_weights": True,
    }
    tool = TRAINING_TOOLS[framework]()
    argv = [
        f"--signal={signal_dir}",
        "--pattern-signal=*.dl1.h5",
        f"--output={output_dir}",
        f"--model-path={model_path}",
        f"--csv-summary={csv_summary}",
        f"--tensorboard-train-log={train_log}",
        f"--tensorboard-val-log={val_log}",
        f"--TrainCTLearnModel.provenance_log={output_dir}/{tool.name}.provenance.log",
        "--reco=energy",
        "--TrainCTLearnModel.model_type=SingleCNN",
        "--TrainCTLearnModel.n_epochs=2",
        "--TrainCTLearnModel.batch_size=4",
        f"--TrainCTLearnModel.save_best_validation_only={save_best_validation_only}",
        f"--TrainCTLearnModel.early_stopping={early_stopping}",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--DLImageReader.allowed_tels=[7, 13, 15, 16, 17, 19]",
    ]

    assert run_tool(tool, argv=argv, cwd=tmp_path) == 0
    assert tool.save_best_validation_only is save_best_validation_only
    assert tool.early_stopping == early_stopping
    assert (
        model_path.read_bytes()
        == (output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}").read_bytes()
    )
    assert csv_summary.read_bytes() == (output_dir / "training_log.csv").read_bytes()
    for subfolder, custom_log in (("train", train_log), ("validation", val_log)):
        event_files = list((output_dir / subfolder).glob("events.out.tfevents.*"))
        assert len(event_files) == 1
        assert custom_log.read_bytes() == event_files[0].read_bytes()
    provenance_file = output_dir / f"{tool.name}.provenance.log"
    assert provenance_file.exists(), f"Provenance log not found in {output_dir}"

    if framework == "Keras":
        checkpoint = next(
            callback
            for callback in tool.callbacks
            if callback.__class__.__name__ == "LoggingModelCheckpoint"
        )
        early_stopping_callback = next(
            callback
            for callback in tool.callbacks
            if callback.__class__.__name__ == "EarlyStopping"
        )
        assert checkpoint.save_best_only is save_best_validation_only
        assert early_stopping_callback.patience == early_stopping["patience"]
        assert early_stopping_callback.restore_best_weights
    else:
        # With zero patience, PyTorch stops after the first epoch.
        assert len(pd.read_csv(output_dir / "training_log.csv")) == 1


def test_pytorch_workers_configuration_error(tmp_path):
    """
    Test that TrainCTLearnPyTorchModel raises a ToolConfigurationError
    when persistent_workers=True and num_workers=0.
    """
    tool = TRAINING_TOOLS["PyTorch"]()
    tool.output_dir = tmp_path / "output"
    tool.num_workers = 0
    tool.persistent_workers = True

    with pytest.raises(
        ToolConfigurationError,
        match="Cannot set persistent_workers=True when num_workers=0",
    ):
        tool.setup_framework()


@pytest.mark.parametrize(
    ("framework", "invalid_path", "message"),
    [
        ("PyTorch", "model.keras", "must have a .pth extension"),
        ("Keras", "model.pth", "must have a .keras extension"),
    ],
)
def test_model_path_extension_error(framework, invalid_path, message, tmp_path):
    tool = TRAINING_TOOLS[framework]()
    tool.output_dir = tmp_path / "output"
    tool.model_path = str(tmp_path / invalid_path)

    with pytest.raises(ToolConfigurationError, match=message):
        tool.setup_framework()


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_train_model_empty_patterns(framework, tmp_path):
    """
    Test that TrainCTLearnModel raises a ToolConfigurationError
    when signal or background file patterns match 0 files.
    """
    tool = TRAINING_TOOLS[framework]()

    tool.input_dir_signal = tmp_path
    tool.file_pattern_signal = ["nonexistent_*.h5"]
    tool.output_dir = tmp_path / "output"

    with pytest.raises(ToolConfigurationError, match="No signal files found in"):
        tool.setup()

    # Create a dummy signal file so the first check passes
    (tmp_path / "signal_1.h5").touch()
    tool.file_pattern_signal = ["signal_*.h5"]

    tool.input_dir_background = tmp_path
    tool.file_pattern_background = ["nonexistent_background_*.h5"]

    with pytest.raises(ToolConfigurationError, match="No background files found in"):
        tool.setup()


def test_train_model_rejects_existing_output_directory(tmp_path, monkeypatch):
    tool = _make_setup_tool(tmp_path, monkeypatch, reader=None)
    tool.output_dir.mkdir()

    with pytest.raises(ToolConfigurationError, match="already exists"):
        tool.setup()


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize(
    ("attribute", "option"),
    [
        ("tensorboard_train_log_path", "--tensorboard-train-log"),
        ("tensorboard_val_log_path", "--tensorboard-val-log"),
    ],
)
def test_train_model_rejects_invalid_tensorboard_filename(
    tmp_path, framework, attribute, option
):
    tool = TRAINING_TOOLS[framework]()
    tool.output_dir = tmp_path / "output"
    setattr(tool, attribute, tmp_path / "tfevents-directory" / "invalid.log")

    with pytest.raises(ToolConfigurationError, match=f"{option}.*tfevents"):
        tool.setup()


def test_train_model_rejects_missing_reco_tasks(tmp_path, monkeypatch):
    tool = _make_setup_tool(tmp_path, monkeypatch, reader=None)
    tool.reco_tasks = []

    with pytest.raises(
        ToolConfigurationError,
        match="No reconstruction task was selected.*--reco",
    ):
        tool.setup()


def test_train_model_rejects_unsupported_reader(tmp_path, monkeypatch):
    tool = _make_setup_tool(tmp_path, monkeypatch, reader=None)
    tool.dl1dh_reader_type = "DLFeatureVectorReader"

    with pytest.raises(NotImplementedError, match="DLFeatureVectorReader"):
        tool.setup()


def test_train_model_rejects_too_few_events(tmp_path, monkeypatch):
    reader = SimpleNamespace(
        get_n_events=lambda: 1,
        class_weight={},
        mode="mono",
        selected_telescopes=["LST_LST_LSTCam"],
    )
    tool = _make_setup_tool(tmp_path, monkeypatch, reader)

    with pytest.raises(ValueError, match="not enough to form a batch"):
        tool.setup()


def test_train_model_rejects_classification_with_one_class(tmp_path, monkeypatch):
    reader = SimpleNamespace(
        get_n_events=lambda: 4,
        class_weight=None,
        n_signal_events=4,
        n_bkg_events=0,
        mode="mono",
        selected_telescopes=["LST_LST_LSTCam"],
    )
    tool = _make_setup_tool(tmp_path, monkeypatch, reader)
    tool.reco_tasks = ["type"]

    with pytest.raises(ValueError, match="less than two classes"):
        tool.setup()


@pytest.mark.parametrize(
    ("reader_mode", "selected_telescopes", "sort_by_intensity", "message"),
    [
        ("mono", [], False, "mono mode"),
        (
            "stereo",
            ["LST_LST_LSTCam", "MST_MST_NectarCam"],
            False,
            "multiple telescope types",
        ),
        ("stereo", ["LST_LST_LSTCam"], True, "sorting by intensity"),
    ],
)
def test_train_model_rejects_invalid_stacking_options(
    tmp_path, monkeypatch, reader_mode, selected_telescopes, sort_by_intensity, message
):
    reader = SimpleNamespace(
        get_n_events=lambda: 4,
        class_weight={},
        mode=reader_mode,
        selected_telescopes=selected_telescopes,
    )
    tool = _make_setup_tool(tmp_path, monkeypatch, reader)
    tool.stack_telescope_images = True
    tool.sort_by_intensity = sort_by_intensity

    with pytest.raises(ToolConfigurationError, match=message):
        tool.setup()


@pytest.mark.parametrize(
    ("option", "value", "missing_key"),
    [
        ("optimizer", {"name": "Adam"}, "base_learning_rate"),
        (
            "lr_reducing",
            {"factor": 0.5, "patience": 5, "min_delta": 0.01},
            "min_lr",
        ),
        (
            "early_stopping",
            {"monitor": "val_loss", "patience": 4, "verbose": 1},
            "restore_best_weights",
        ),
    ],
)
def test_train_model_rejects_incomplete_training_options(
    tmp_path, monkeypatch, option, value, missing_key
):
    reader = SimpleNamespace(
        get_n_events=lambda: 4,
        class_weight={},
        mode="mono",
        selected_telescopes=["LST_LST_LSTCam"],
    )
    tool = _make_setup_tool(tmp_path, monkeypatch, reader)
    setattr(tool, option, value)

    with pytest.raises(TraitError, match=missing_key):
        tool.setup()


def test_logging_checkpoint_handles_missing_monitor(tmp_path):
    checkpoint_path = tmp_path / "best.keras"
    model = Mock()
    callback = LoggingModelCheckpoint(
        logging.getLogger(__name__),
        filepath=str(checkpoint_path),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
    )
    callback.set_model(model)

    callback.on_epoch_end(0, logs={"loss": 0.5})

    model.save.assert_called_once_with(str(checkpoint_path), overwrite=True)


def test_train_model_output_dir_trait_rejects_existing_directory(tmp_path):
    """Verify output_dir trait has exists=False and rejects existing directories."""
    existing_dir = tmp_path / "already_here"
    existing_dir.mkdir()
    tool = TRAINING_TOOLS["PyTorch"]()
    with pytest.raises(TraitError, match="exists but must not"):
        tool.output_dir = existing_dir


def test_copy_outputs_to_custom_paths_creates_parents_and_checks_tfevents(tmp_path):
    """Verify _copy_outputs_to_custom_paths creates parent dirs and guards missing tfevents."""
    tool = TRAINING_TOOLS["PyTorch"]()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    tool.output_dir = tmp_path / "nonexistent_for_trait"
    tool._trait_values["output_dir"] = output_dir

    (output_dir / "ctlearn_model.pth").write_bytes(b"model-bytes")
    (output_dir / "training_log.csv").write_text("epoch,loss\n0,0.1\n")
    (output_dir / "train").mkdir()
    (output_dir / "validation").mkdir()
    (output_dir / "train" / "events.out.tfevents.123").write_bytes(b"train-tb")
    (output_dir / "validation" / "events.out.tfevents.456").write_bytes(b"val-tb")

    custom_model = tmp_path / "nested" / "models" / "custom.pth"
    custom_csv = tmp_path / "nested" / "logs" / "summary.csv"
    custom_train_tb = tmp_path / "nested" / "tb" / "train.tfevents"
    custom_val_tb = tmp_path / "nested" / "tb" / "val.tfevents"
    tool.model_path = custom_model
    tool.csv_summary_path = custom_csv
    tool.tensorboard_train_log_path = custom_train_tb
    tool.tensorboard_val_log_path = custom_val_tb

    tool._copy_outputs_to_custom_paths()

    assert custom_model.read_bytes() == b"model-bytes"
    assert custom_csv.read_text() == "epoch,loss\n0,0.1\n"
    assert custom_train_tb.read_bytes() == b"train-tb"
    assert custom_val_tb.read_bytes() == b"val-tb"

    # Missing tfevents file should raise a descriptive FileNotFoundError
    (output_dir / "validation" / "events.out.tfevents.456").unlink()
    with pytest.raises(FileNotFoundError, match="events.out.tfevents"):
        tool._copy_outputs_to_custom_paths()


def test_keras_train_tool_setup_framework_defaults_and_metrics(tmp_path):
    """Verify TrainCTLearnKerasModel defaults, validation_loader seed, and _get_losses_and_metrics."""
    tool = TRAINING_TOOLS["Keras"]()
    tool.output_dir = tmp_path / "keras_out"
    tool.reco_tasks = ["energy"]
    tool.dl1dh_reader = SimpleNamespace(mode="mono", input_shape=(16, 16, 2))
    tool.training_indices = [0, 1, 2, 3]
    tool.validation_indices = [4, 5]
    tool.random_seed = 7

    tool.setup_framework()

    assert isinstance(tool.model_path, Path)
    assert tool.model_path == tool.output_dir / "ctlearn_model.keras"
    assert tool.training_loader.random_seed == 7
    assert tool.validation_loader.random_seed is None
    losses, metrics = tool._get_losses_and_metrics(tool.reco_tasks)
    assert "energy" in losses
    assert "energy" in metrics


def test_pytorch_train_tool_setup_framework_defaults_and_spawn_context(tmp_path):
    """Verify TrainCTLearnPyTorchModel defaults to Path and spawn multiprocessing context."""
    tool = TRAINING_TOOLS["PyTorch"]()
    tool.output_dir = tmp_path / "pytorch_out"
    tool.reco_tasks = ["energy"]
    tool.num_workers = 2
    tool.dl1dh_reader = SimpleNamespace(
        mode="mono",
        input_shape=(16, 16, 2),
        class_weight=None,
    )
    tool.training_indices = [0, 1, 2, 3]
    tool.validation_indices = [4, 5]

    tool.setup_framework()
    tool.train_writer.close()
    tool.val_writer.close()

    assert isinstance(tool.model_path, Path)
    assert tool.model_path == tool.output_dir / "ctlearn_model.pth"
    assert tool.training_loader.multiprocessing_context._name == "spawn"
    assert tool.validation_loader.multiprocessing_context._name == "spawn"


def test_pytorch_early_stopping_restores_actual_best_weights(tmp_path, monkeypatch):
    """Verify EarlyStopping(restore_best_weights=True) restores cloned best weights, not mutated final weights."""
    config = Config(
        {
            "SingleCNN": {
                "architecture": [{"filters": 2, "kernel_size": 3, "number": 1}],
                "attention_mechanism": None,
                "head_layers": {"energy": [4, 1]},
                "head_activation_function": {"energy": "relu"},
            }
        }
    )
    tool = TRAINING_TOOLS["PyTorch"](config=config)
    tool.output_dir = tmp_path / "es_out"
    tool.model_type = "SingleCNN"
    tool.reco_tasks = ["energy"]
    tool.n_epochs = 4
    tool.save_best_validation_only = False
    tool.lr_reducing = None
    tool.early_stopping = {
        "monitor": "val_loss",
        "patience": 2,
        "verbose": 0,
        "restore_best_weights": True,
    }
    tool.dl1dh_reader = SimpleNamespace(
        mode="mono",
        input_shape=(16, 16, 2),
        image_mappers={},
        class_weight=None,
    )
    tool.training_indices = [0, 1]
    tool.validation_indices = [2, 3]
    tool.learning_rate = 1e-3
    tool.adam_epsilon = 1e-8
    tool.setup_framework()

    monkeypatch.setattr(
        "ctlearn.tools.pytorch.train_model.validate_conv_backend",
        lambda *args, **kwargs: True,
    )

    val_losses = iter([0.2, 0.5, 0.8, 1.0])
    epoch_counter = {"idx": 0}
    best_snapshot = {}

    def fake_train_epoch():
        with torch.no_grad():
            for param in tool.model.parameters():
                param.add_(1.0)
        if epoch_counter["idx"] == 0:
            for k, v in tool.model.state_dict().items():
                best_snapshot[k] = v.detach().cpu().clone()
        epoch_counter["idx"] += 1
        return 0.1, {"mae_energy": 0.1}

    def fake_validate_epoch():
        loss = next(val_losses)
        return loss, {"mae_energy": loss}

    monkeypatch.setattr(tool, "_train_epoch", fake_train_epoch)
    monkeypatch.setattr(tool, "_validate_epoch", fake_validate_epoch)

    tool.start()

    assert epoch_counter["idx"] == 3  # stopped after 2 non-improving epochs
    restored = tool.model.state_dict()
    for key, expected_tensor in best_snapshot.items():
        assert torch.allclose(restored[key].cpu(), expected_tensor), (
            f"Parameter {key} was not restored to best epoch weights"
        )
    # Double check best weights differ from final epoch (which was shifted by +2.0)
    first_param_key = next(iter(best_snapshot))
    assert not np.allclose(
        restored[first_param_key].cpu().numpy(),
        best_snapshot[first_param_key].numpy() + 2.0,
    )


def test_train_model_import_emits_no_none_default_warning(monkeypatch):
    """Verify importing TrainCTLearnModel emits no NoneDefaultNotAllowedWarning."""
    original_module = importlib.import_module("ctlearn.tools.train_model")
    monkeypatch.delitem(sys.modules, "ctlearn.tools.train_model")
    monkeypatch.setattr(ctlearn_tools, "train_model", original_module, raising=False)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", NoneDefaultNotAllowedWarning)
        reloaded_module = importlib.import_module("ctlearn.tools.train_model")

    assert hasattr(reloaded_module, "TrainCTLearnModel")
    assert [
        warning
        for warning in recorded
        if issubclass(warning.category, NoneDefaultNotAllowedWarning)
    ] == []


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_train_model_rejects_missing_output_dir(framework):
    """Verify missing output_dir raises ToolConfigurationError in setup()."""
    tool = TRAINING_TOOLS[framework]()

    with pytest.raises(ToolConfigurationError, match="output_dir must be specified"):
        tool.setup()


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_train_model_rejects_missing_input_dir_signal(tmp_path, framework):
    """Verify missing input_dir_signal raises ToolConfigurationError in setup()."""
    tool = TRAINING_TOOLS[framework]()
    tool.output_dir = tmp_path / "output"

    with pytest.raises(
        ToolConfigurationError, match="input_dir_signal must be specified"
    ):
        tool.setup()
