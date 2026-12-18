"""Tests for lazy session fixture registries and compact test model configs."""

from pathlib import Path

import pytest
from traitlets.config.loader import Config

from ctlearn.conftest import FAST_TEST_MODEL_CONFIG, _LazyTrainedModelRegistry
from ctlearn.core.keras.model import KerasResNet, KerasSingleCNN
from ctlearn.core.pytorch.model import PyTorchResNet, PyTorchSingleCNN


def test_lazy_trained_model_registry_builds_on_demand_and_caches(tmp_path):
    built_calls: list[tuple[str, str, str, str, Path]] = []

    def _fake_builder(
        key: str,
        framework: str,
        telescope_type: str,
        reco_task: str,
        output_dir: Path,
    ) -> Path:
        built_calls.append((key, framework, telescope_type, reco_task, output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        model_file = output_dir / (
            "ctlearn_model.keras" if framework == "Keras" else "ctlearn_model.pth"
        )
        model_file.write_text(f"model:{key}\n", encoding="utf-8")
        return model_file

    specs = {
        "Keras_LST_energy": ("Keras", "LST", "energy"),
        "PyTorch_LST_energy": ("PyTorch", "LST", "energy"),
        "PyTorch_MST_type": ("PyTorch", "MST", "type"),
    }
    base_dir = tmp_path / "models"
    stale_dir = base_dir / "ctlearn_PyTorch_LST_energy"
    stale_dir.mkdir(parents=True)
    stale_file = stale_dir / "stale.tmp"
    stale_file.write_text("stale", encoding="utf-8")

    registry = _LazyTrainedModelRegistry(specs, base_dir, _fake_builder)

    # Instantiation must not build any model upfront
    assert built_calls == []
    assert len(registry) == 3
    assert list(registry) == list(specs)
    assert "PyTorch_LST_energy" in registry
    assert "Unknown_Key" not in registry

    # Access only one key -> cleans stale partial dir and trains only that key once
    first_path = registry["PyTorch_LST_energy"]
    assert first_path.is_file()
    assert not stale_file.exists()
    assert len(built_calls) == 1
    assert built_calls[0][:4] == ("PyTorch_LST_energy", "PyTorch", "LST", "energy")

    # Lock and done markers live in base_dir (outside output_dir so rmtree never unlinks the lock)
    assert (base_dir / ".ctlearn_PyTorch_LST_energy.lock").is_file()
    assert (base_dir / ".ctlearn_PyTorch_LST_energy.done").is_file()
    assert not (first_path.parent / "ctlearn_model.pth.lock").exists()
    assert not (first_path.parent / "ctlearn_model.pth.done").exists()

    # Repeated lookup uses cached path without retraining
    assert registry["PyTorch_LST_energy"] == first_path
    assert len(built_calls) == 1

    # Fresh registry pointing at the same base_dir reuses the .done artifact on disk
    second_registry = _LazyTrainedModelRegistry(specs, base_dir, _fake_builder)
    assert second_registry["PyTorch_LST_energy"] == first_path
    assert len(built_calls) == 1

    with pytest.raises(KeyError):
        _ = registry["Missing_Key"]


def test_fast_test_model_config_constructs_valid_resnet_and_singlecnn():
    for section in ("ResNet", "SingleCNN"):
        filter_counts = [
            layer["filters"]
            for layer in FAST_TEST_MODEL_CONFIG[section]["architecture"]
        ]
        assert filter_counts
        assert all(f >= 16 and f % 16 == 0 for f in filter_counts)

    cfg = Config(FAST_TEST_MODEL_CONFIG)
    tasks = ["type", "energy", "cameradirection", "skydirection"]

    pt_resnet = PyTorchResNet(input_shape=(2, 55, 55), tasks=tasks, config=cfg)
    assert pt_resnet.residual_block_type == "basic"
    assert len(pt_resnet.architecture) == 2
    assert pt_resnet.attention["reduction_ratio"] == 4
    assert pt_resnet.head_layers["energy"] == [16, 1]

    pt_cnn = PyTorchSingleCNN(input_shape=(2, 55, 55), tasks=tasks, config=cfg)
    assert len(pt_cnn.architecture) == 2
    assert pt_cnn.attention["reduction_ratio"] == 4
    assert pt_cnn.head_layers["type"] == [16, 2]

    keras_resnet = KerasResNet(input_shape=(55, 55, 2), tasks=tasks, config=cfg)
    assert keras_resnet.residual_block_type == "basic"
    assert len(keras_resnet.architecture) == 2
    assert keras_resnet.attention["reduction_ratio"] == 4
    assert keras_resnet.head_layers["energy"] == [16, 1]

    keras_cnn = KerasSingleCNN(input_shape=(55, 55, 2), tasks=tasks, config=cfg)
    assert len(keras_cnn.architecture) == 2
    assert keras_cnn.attention["reduction_ratio"] == 4
    assert keras_cnn.head_layers["type"] == [16, 2]
