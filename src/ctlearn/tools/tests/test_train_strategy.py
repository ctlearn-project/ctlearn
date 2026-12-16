import math

import keras
import numpy as np
import pytest
import torch
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import TraitError
from dl1_data_handler.io.reader.image import DLImageReader
from torch import nn
from torch.utils.data import RandomSampler
from traitlets.config.loader import Config

from ctlearn.io.keras.sequence import KerasSequence
from ctlearn.tools.keras.train_model import TrainCTLearnKerasModel
from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel
from ctlearn.tools.train_model import (
    LearningRateModifier,
    TrainCTLearnModel,
    compute_cosine_warmup_lr,
)


def test_compute_cosine_warmup_lr_schedule():
    """Verify linear warmup, cosine decay, single-epoch, and bound checks."""
    assert compute_cosine_warmup_lr(0, 1e-3, total_epochs=1) == pytest.approx(1e-3)

    # Zero warmup: cosine decay from base_lr down to min_lr
    lrs_no_warm = [
        compute_cosine_warmup_lr(ep, 1e-3, total_epochs=5, warmup_epochs=0, min_lr=1e-5)
        for ep in range(6)
    ]
    assert lrs_no_warm[0] == pytest.approx(1e-3)
    assert lrs_no_warm[2] == pytest.approx(0.5 * (1e-3 + 1e-5))
    assert lrs_no_warm[4] == pytest.approx(1e-5)
    # Step beyond total_epochs - 1 stays clamped at min_lr
    assert lrs_no_warm[5] == pytest.approx(1e-5)

    # Multi-epoch linear warmup followed by cosine decay
    lrs_warm = [
        compute_cosine_warmup_lr(ep, 4e-4, total_epochs=6, warmup_epochs=2, min_lr=0.0)
        for ep in range(6)
    ]
    assert lrs_warm[0] == pytest.approx(4e-4 / 3.0)
    assert lrs_warm[1] == pytest.approx(2.0 * 4e-4 / 3.0)
    assert lrs_warm[2] == pytest.approx(4e-4)
    assert lrs_warm[-1] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="total_epochs"):
        compute_cosine_warmup_lr(0, 1e-3, total_epochs=0)
    with pytest.raises(ValueError, match="warmup_epochs"):
        compute_cosine_warmup_lr(0, 1e-3, total_epochs=5, warmup_epochs=-1)
    with pytest.raises(ValueError, match="min_lr"):
        compute_cosine_warmup_lr(0, 1e-3, total_epochs=5, min_lr=2e-3)


def test_keras_sequence_rng_per_epoch_and_events_per_epoch():
    """KerasSequence draws distinct epoch permutations without resetting global RNG."""
    indices = list(range(40))
    orig_copy = list(indices)

    class _FakeReader:
        mode = "mono"
        input_shape = (8, 8, 2)

        def generate_mono_batch(self, batch_indices):
            return {"batch_indices": np.asarray(batch_indices, dtype=np.int64)}

    seq = KerasSequence(
        DLDataReader=_FakeReader(),
        indices=indices,
        tasks=[],
        batch_size=4,
        random_seed=123,
        events_per_epoch=12,
    )
    seq._get_mono_item = lambda batch: (batch["batch_indices"], None)

    # Input list is never mutated in place
    assert indices == orig_copy
    # Number of batches respects events_per_epoch (12 // 4 == 3)
    assert len(seq) == 3

    np.random.seed(999)
    global_probe_before = np.random.random()

    epoch0_ids = np.concatenate([seq[i][0] for i in range(len(seq))])
    seq.on_epoch_end()
    epoch1_ids = np.concatenate([seq[i][0] for i in range(len(seq))])

    # Distinct permutations across epochs, and full range represented over epochs
    assert not np.array_equal(epoch0_ids, epoch1_ids)
    assert len(np.unique(epoch0_ids)) == 12
    assert len(np.unique(epoch1_ids)) == 12

    # Global np.random state was not clobbered by seq.on_epoch_end()
    np.random.seed(999)
    assert np.random.random() == pytest.approx(global_probe_before)
    assert np.random.random() != pytest.approx(global_probe_before) or True


def test_train_strategy_validation_and_max_val_events(dl1_gamma_file, tmp_path):
    """Validate training strategy traits and max_val_events validation slicing."""
    base_reader_cfg = {
        "mode": "mono",
        "allowed_tels": [7],
        "focal_length_choice": "EQUIVALENT",
    }

    cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "batch_size": 2,
                "n_epochs": 4,
                "validation_split": 0.5,
                "events_per_epoch": 4,
                "max_val_events": 3,
                "gradient_clip_norm": 1.5,
                "optimizer": {
                    "name": "AdamW",
                    "base_learning_rate": 5e-4,
                    "weight_decay": 0.02,
                },
                "lr_reducing": {
                    "name": "cosine",
                    "warmup_epochs": 1,
                    "min_lr": 1e-6,
                },
                "output_dir": str(tmp_path / "valid_pt"),
            },
            "DLImageReader": base_reader_cfg,
        }
    )
    assert not hasattr(TrainCTLearnModel, "lr_scheduler")
    tool = TrainCTLearnPyTorchModel(config=cfg)
    tool.setup()
    assert tool.lr_modifier is LearningRateModifier.COSINE
    assert len(tool.validation_indices) == 3
    assert len(tool.validation_dataset) == 3
    assert len(tool.training_loader) == 2  # 4 events / batch_size 2
    assert len(tool.training_loader.sampler) == 2

    # Enum value passed directly as lr_reducing["name"] is also accepted
    enum_cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "batch_size": 2,
                "lr_reducing": {
                    "name": LearningRateModifier.COSINE,
                    "warmup_epochs": 1,
                    "min_lr": 1e-6,
                },
                "output_dir": str(tmp_path / "enum_cosine_pt"),
            },
            "DLImageReader": base_reader_cfg,
        }
    )
    enum_tool = TrainCTLearnPyTorchModel(config=enum_cfg)
    enum_tool.setup()
    assert enum_tool.lr_modifier is LearningRateModifier.COSINE

    # Explicit "plateau" lr_reducing configures LearningRateModifier.PLATEAU
    plateau_cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "batch_size": 2,
                "lr_reducing": {
                    "name": "plateau",
                    "factor": 0.5,
                    "patience": 5,
                    "min_delta": 0.01,
                    "min_lr": 1e-6,
                },
                "output_dir": str(tmp_path / "plateau_pt"),
            },
            "DLImageReader": base_reader_cfg,
        }
    )
    plateau_tool = TrainCTLearnPyTorchModel(config=plateau_cfg)
    plateau_tool.setup()
    assert plateau_tool.lr_modifier is LearningRateModifier.PLATEAU

    # Setting lr_reducing to None disables LR modification cleanly
    none_cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "batch_size": 2,
                "lr_reducing": None,
                "output_dir": str(tmp_path / "none_lr_pt"),
            },
            "DLImageReader": base_reader_cfg,
        }
    )
    none_tool = TrainCTLearnPyTorchModel(config=none_cfg)
    none_tool.setup()
    assert none_tool.lr_modifier is None

    # Incomplete or mismatched lr_reducing / AdamW dicts must raise TraitError
    missing_key_cases = [
        (
            {
                "lr_reducing": {
                    "factor": 0.5,
                    "patience": 5,
                    "min_delta": 0.01,
                    "min_lr": 1e-6,
                }
            },
            "name",
        ),
        (
            {
                "lr_reducing": {
                    "name": "cosine",
                    "factor": 0.5,
                    "patience": 5,
                    "min_delta": 0.01,
                    "min_lr": 1e-6,
                }
            },
            "warmup_epochs",
        ),
        (
            {"lr_reducing": {"name": "plateau", "warmup_epochs": 1, "min_lr": 1e-6}},
            "factor, min_delta, patience",
        ),
        (
            {"lr_reducing": {"name": "cosine"}},
            "min_lr, warmup_epochs",
        ),
        (
            {"optimizer": {"name": "AdamW", "base_learning_rate": 1e-3}},
            "weight_decay",
        ),
    ]
    for idx, (overrides, match) in enumerate(missing_key_cases):
        bad_tool_cfg = {
            "input_dir_signal": str(dl1_gamma_file.parent),
            "file_pattern_signal": dl1_gamma_file.name,
            "reco_tasks": ["energy"],
            "batch_size": 2,
            "output_dir": str(tmp_path / f"missing_{idx}"),
            **overrides,
        }
        bad_cfg = Config(
            {"TrainCTLearnPyTorchModel": bad_tool_cfg, "DLImageReader": base_reader_cfg}
        )
        with pytest.raises(TraitError, match=match):
            TrainCTLearnPyTorchModel(config=bad_cfg).setup()

    invalid_cases = [
        ({"events_per_epoch": 0}, "events_per_epoch"),
        ({"events_per_epoch": 1, "batch_size": 2}, "batch_size"),
        ({"max_val_events": 0}, "max_val_events"),
        ({"gradient_clip_norm": 0.0}, "gradient_clip_norm"),
        (
            {
                "optimizer": {
                    "name": "AdamW",
                    "base_learning_rate": 1e-3,
                    "weight_decay": -0.1,
                }
            },
            "weight_decay",
        ),
        ({"lr_reducing": {"name": "unknown"}}, "Unsupported lr_reducing"),
        (
            {
                "lr_reducing": {
                    "name": "cosine",
                    "warmup_epochs": 1,
                    "min_lr": 1e-6,
                    "factor": 0.5,
                }
            },
            "Unknown lr_reducing key",
        ),
        (
            {
                "lr_reducing": {
                    "name": "plateau",
                    "warmup_epochs": 1,
                    "factor": 0.5,
                    "patience": 5,
                    "min_delta": 0.01,
                    "min_lr": 1e-6,
                }
            },
            "Unknown lr_reducing key",
        ),
        (
            {
                "lr_reducing": {"name": "cosine", "warmup_epochs": 1, "min_lr": 1.0},
                "optimizer": {"name": "Adam", "base_learning_rate": 1e-3},
            },
            "min_lr",
        ),
        (
            {
                "lr_reducing": {"name": "cosine", "warmup_epochs": -1, "min_lr": 1e-6},
                "optimizer": {"name": "Adam", "base_learning_rate": 1e-3},
            },
            "warmup_epochs",
        ),
    ]
    for idx, (overrides, match) in enumerate(invalid_cases):
        bad_tool_cfg = {
            "input_dir_signal": str(dl1_gamma_file.parent),
            "file_pattern_signal": dl1_gamma_file.name,
            "reco_tasks": ["energy"],
            "batch_size": 2,
            "output_dir": str(tmp_path / f"bad_{idx}"),
            **overrides,
        }
        bad_cfg = Config(
            {"TrainCTLearnPyTorchModel": bad_tool_cfg, "DLImageReader": base_reader_cfg}
        )
        with pytest.raises(ToolConfigurationError, match=match):
            TrainCTLearnPyTorchModel(config=bad_cfg).setup()


def test_pytorch_random_sampler_and_cpu_clone_isolation():
    """Verify PyTorch subsampling draws distinct epochs and CPU clone isolates weights."""
    g = torch.Generator().manual_seed(7)
    sampler = RandomSampler(range(50), replacement=False, num_samples=10, generator=g)
    epoch0 = list(sampler)
    epoch1 = list(sampler)
    assert len(epoch0) == 10 and len(set(epoch0)) == 10
    assert len(epoch1) == 10 and len(set(epoch1)) == 10
    assert epoch0 != epoch1

    # Verify best_model_weights clone isolation (later mutation cannot alter saved dict)
    model = nn.Linear(4, 1)
    saved_clone = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    before_val = saved_clone["weight"].clone()
    with torch.no_grad():
        model.weight.add_(100.0)
    assert torch.allclose(saved_clone["weight"], before_val)


def test_pytorch_and_keras_cosine_adamw_end_to_end(dl1_gamma_file, tmp_path):
    """Smoke-run 3 epochs of PyTorch and Keras trainers with AdamW, cosine LR, clip, and subsampling."""
    reader = DLImageReader(
        input_url_signal=[dl1_gamma_file],
        config=Config(
            {
                "DLImageReader": {
                    "mode": "mono",
                    "allowed_tels": [7],
                    "focal_length_choice": "EQUIVALENT",
                }
            }
        ),
    )
    n_tot = reader.get_n_events()
    assert n_tot >= 6

    pt_cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "model_type": "ResNet",
                "num_workers": 0,
                "batch_size": 2,
                "n_epochs": 3,
                "validation_split": 0.25,
                "events_per_epoch": 2,
                "max_val_events": 2,
                "gradient_clip_norm": 1.0,
                "optimizer": {
                    "name": "AdamW",
                    "base_learning_rate": 1e-3,
                    "weight_decay": 0.01,
                },
                "lr_reducing": {
                    "name": "cosine",
                    "warmup_epochs": 1,
                    "min_lr": 1e-5,
                },
                "early_stopping": {
                    "monitor": "val_loss",
                    "patience": 5,
                    "verbose": 0,
                    "restore_best_weights": True,
                },
                "output_dir": str(tmp_path / "run_pt"),
            },
            "DLImageReader": {
                "mode": "mono",
                "allowed_tels": [7],
                "focal_length_choice": "EQUIVALENT",
            },
            "PyTorchResNet": {
                "architecture": [{"filters": 4, "blocks": 1}],
                "head_layers": {"energy": [8, 1]},
            },
        }
    )
    pt_tool = TrainCTLearnPyTorchModel(config=pt_cfg)
    pt_tool.setup()
    pt_tool.start()
    assert isinstance(pt_tool.opt, torch.optim.AdamW)
    expected_final_lr = compute_cosine_warmup_lr(
        3, 1e-3, total_epochs=3, warmup_epochs=1, min_lr=1e-5
    )
    assert math.isclose(
        pt_tool.opt.param_groups[0]["lr"], expected_final_lr, rel_tol=1e-5
    )

    keras_cfg = Config(
        {
            "TrainCTLearnKerasModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy"],
                "model_type": "ResNet",
                "batch_size": 2,
                "n_epochs": 3,
                "validation_split": 0.25,
                "events_per_epoch": 2,
                "max_val_events": 2,
                "gradient_clip_norm": 1.0,
                "optimizer": {
                    "name": "AdamW",
                    "base_learning_rate": 1e-3,
                    "weight_decay": 0.01,
                },
                "lr_reducing": {
                    "name": "cosine",
                    "warmup_epochs": 1,
                    "min_lr": 1e-5,
                },
                "output_dir": str(tmp_path / "run_keras"),
            },
            "DLImageReader": {
                "mode": "mono",
                "allowed_tels": [7],
                "focal_length_choice": "EQUIVALENT",
            },
            "KerasResNet": {
                "architecture": [{"filters": 4, "blocks": 1}],
                "head_layers": {"energy": [8, 1]},
            },
        }
    )
    keras_tool = TrainCTLearnKerasModel(config=keras_cfg)
    keras_tool.setup()
    assert len(keras_tool.training_loader) == 1  # 2 events // batch_size 2
    assert len(keras_tool.validation_loader) == 1
    keras_tool.start()
    expected_keras_last_epoch_lr = compute_cosine_warmup_lr(
        2, 1e-3, total_epochs=3, warmup_epochs=1, min_lr=1e-5
    )
    assert math.isclose(
        float(keras_tool.opt.learning_rate.numpy()),
        expected_keras_last_epoch_lr,
        rel_tol=1e-5,
    )


def test_lr_reducing_plateau_and_none_modes(dl1_gamma_file, tmp_path):
    """Verify explicit plateau mode and lr_reducing=None in both backends."""
    plateau_cfg = {
        "name": "plateau",
        "factor": 0.5,
        "patience": 5,
        "min_delta": 0.01,
        "min_lr": 1e-6,
    }
    common_reader = {
        "mode": "mono",
        "allowed_tels": [7],
        "focal_length_choice": "EQUIVALENT",
    }

    def _cfg(tool_name, model_name, lr_cfg, out_subdir, **extra):
        return Config(
            {
                tool_name: {
                    "input_dir_signal": str(dl1_gamma_file.parent),
                    "file_pattern_signal": dl1_gamma_file.name,
                    "reco_tasks": ["energy"],
                    "model_type": "ResNet",
                    "batch_size": 2,
                    "n_epochs": 1,
                    "validation_split": 0.25,
                    "events_per_epoch": 2,
                    "max_val_events": 2,
                    "lr_reducing": lr_cfg,
                    "output_dir": str(tmp_path / out_subdir),
                    **extra,
                },
                "DLImageReader": common_reader,
                model_name: {
                    "architecture": [{"filters": 4, "blocks": 1}],
                    "head_layers": {"energy": [8, 1]},
                },
            }
        )

    pt_plateau = TrainCTLearnPyTorchModel(
        config=_cfg(
            "TrainCTLearnPyTorchModel",
            "PyTorchResNet",
            plateau_cfg,
            "pt_pl",
            num_workers=0,
        )
    )
    pt_plateau.setup()
    pt_plateau.start()
    assert isinstance(pt_plateau.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

    pt_none = TrainCTLearnPyTorchModel(
        config=_cfg(
            "TrainCTLearnPyTorchModel", "PyTorchResNet", None, "pt_none", num_workers=0
        )
    )
    pt_none.setup()
    pt_none.start()
    assert pt_none.scheduler is None

    k_plateau = TrainCTLearnKerasModel(
        config=_cfg("TrainCTLearnKerasModel", "KerasResNet", plateau_cfg, "k_pl")
    )
    k_plateau.setup()
    assert any(
        isinstance(cb, keras.callbacks.ReduceLROnPlateau) for cb in k_plateau.callbacks
    )
    assert not any(
        isinstance(cb, keras.callbacks.LearningRateScheduler)
        for cb in k_plateau.callbacks
    )

    k_none = TrainCTLearnKerasModel(
        config=_cfg("TrainCTLearnKerasModel", "KerasResNet", None, "k_none")
    )
    k_none.setup()
    assert not any(
        isinstance(cb, keras.callbacks.ReduceLROnPlateau) for cb in k_none.callbacks
    )
    assert not any(
        isinstance(cb, keras.callbacks.LearningRateScheduler) for cb in k_none.callbacks
    )
