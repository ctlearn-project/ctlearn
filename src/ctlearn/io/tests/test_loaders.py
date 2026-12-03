import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from dl1_data_handler.io.reader.image import DLImageReader
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler
from traitlets.config.loader import Config

from ctlearn.io.keras.sequence import KerasSequence
from ctlearn.io.pytorch.dataset import PyTorchDataset


@pytest.mark.parametrize(
    ("dataloader_cls", "expected_features_shape", "channel_axis"),
    [
        (KerasSequence, (1, 112, 112, 2), -1),
        (PyTorchDataset, (1, 2, 112, 112), 1),
    ],
    ids=["Keras", "PyTorch"],
)
@pytest.mark.parametrize(
    ("mode", "allowed_tels", "num_telescopes"),
    [
        ("mono", [7], 1),
        ("stereo", [7, 13, 15], 3),
    ],
    ids=["mono", "stereo"],
)
def test_data_loading(
    dl1_gamma_file,
    dataloader_cls,
    expected_features_shape,
    channel_axis,
    mode,
    allowed_tels,
    num_telescopes,
):
    """Check the mono and stereo data loading for the Keras and PyTorch frameworks"""
    expected_features_shape = list(expected_features_shape)
    expected_features_shape[channel_axis] *= num_telescopes
    # Create a configuration suitable for the test
    config = Config(
        {
            "DLImageReader": {
                "mode": mode,
                "allowed_tels": allowed_tels,
                "focal_length_choice": "EQUIVALENT",
            },
        }
    )
    # Create an image reader
    dl1_reader = DLImageReader(input_url_signal=[dl1_gamma_file], config=config)
    # Initialize the PyTorch Dataset or the Keras Sequence
    dl1_dataset = dataloader_cls(
        DLDataReader=dl1_reader,
        indices=[0],
        tasks=["type", "energy", "cameradirection", "skydirection"],
        stack_telescope_images=mode == "stereo",
    )
    # For PyTorch, wrap in DataLoader to apply batch dimension (dim=0)
    if issubclass(dataloader_cls, PyTorchDataset):
        batch_loader = DataLoader(dl1_dataset, batch_size=1)
        features, labels = next(iter(batch_loader))
        # Optional: convert PyTorch tensor to numpy if labels/features are Tensors
        if hasattr(features, "numpy"):
            features = features.numpy()
    else:
        features, labels = dl1_dataset[0]
    #  Check that all the correct labels are present
    assert (
        "type" in labels
        and "energy" in labels
        and "cameradirection" in labels
        and "skydirection" in labels
    )
    #  Check the shape of the features match the expected ones
    assert features.shape == tuple(expected_features_shape)


def test_keras_sequence_epoch_shuffling_and_rng_isolation():
    """Verify KerasSequence shuffles deterministically per epoch without mutating global RNG."""
    reader = SimpleNamespace(mode="mono", input_shape=(8, 8, 2))
    raw_indices = list(range(20))

    np.random.seed(999)
    expected_global_state = np.random.get_state()

    seq = KerasSequence(
        DLDataReader=reader,
        indices=raw_indices,
        tasks=["energy"],
        batch_size=4,
        random_seed=42,
    )
    # Caller's input list should not be mutated in place.
    assert raw_indices == list(range(20))

    epoch_0 = list(seq.indices)
    seq.on_epoch_end()
    epoch_1 = list(seq.indices)
    seq.on_epoch_end()
    epoch_2 = list(seq.indices)

    assert sorted(epoch_0) == raw_indices
    assert sorted(epoch_1) == raw_indices
    assert sorted(epoch_2) == raw_indices
    assert epoch_0 != epoch_1
    assert epoch_1 != epoch_2

    # Global NumPy RNG state must remain untouched.
    actual_global_state = np.random.get_state()
    assert actual_global_state[0] == expected_global_state[0]
    assert np.array_equal(actual_global_state[1], expected_global_state[1])
    assert actual_global_state[2:] == expected_global_state[2:]

    # Same seed must reproduce identical per-epoch shuffles.
    seq_repeat = KerasSequence(
        DLDataReader=reader,
        indices=raw_indices,
        tasks=["energy"],
        batch_size=4,
        random_seed=42,
    )
    assert list(seq_repeat.indices) == epoch_0
    seq_repeat.on_epoch_end()
    assert list(seq_repeat.indices) == epoch_1

    # random_seed=None must preserve order across epochs.
    seq_unshuffled = KerasSequence(
        DLDataReader=reader,
        indices=raw_indices,
        tasks=["energy"],
        batch_size=4,
        random_seed=None,
    )
    assert list(seq_unshuffled.indices) == raw_indices
    seq_unshuffled.on_epoch_end()
    assert list(seq_unshuffled.indices) == raw_indices


@pytest.mark.parametrize(
    ("mode", "allowed_tels"),
    [
        ("mono", [7]),
        ("stereo", [7, 13, 15]),
    ],
    ids=["mono", "stereo"],
)
def test_pytorch_dataset_spawn_multiprocessing(dl1_gamma_file, mode, allowed_tels):
    """Verify PyTorchDataset works with spawned DataLoader workers and PyTables HDF5 files."""
    config = Config(
        {
            "DLImageReader": {
                "mode": mode,
                "allowed_tels": allowed_tels,
                "focal_length_choice": "EQUIVALENT",
            },
            "TableQualityQuery": {"quality_criteria": []},
        }
    )
    reader = DLImageReader(input_url_signal=[dl1_gamma_file], config=config)
    n_events = min(4, reader.get_n_events())
    dataset = PyTorchDataset(
        DLDataReader=reader,
        indices=list(range(n_events)),
        tasks=["energy"],
        stack_telescope_images=(mode == "stereo"),
    )

    # Pickling must strip open handles without mutating the live reader.
    payload = pickle.dumps(dataset)
    assert all(handle.isopen for handle in reader.files.values())
    restored = pickle.loads(payload)
    assert restored.DLDataReader.files == {}

    single_loader = DataLoader(
        dataset,
        sampler=BatchSampler(SequentialSampler(dataset), batch_size=2, drop_last=False),
        batch_size=None,
        num_workers=0,
    )
    spawn_loader = DataLoader(
        dataset,
        sampler=BatchSampler(SequentialSampler(dataset), batch_size=2, drop_last=False),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
    )

    single_batches = list(single_loader)
    spawn_batches = list(spawn_loader)
    assert len(spawn_batches) == len(single_batches)
    for (x_ref, y_ref), (x_spawn, y_spawn) in zip(single_batches, spawn_batches):
        assert np.allclose(x_spawn.numpy(), x_ref.numpy())
        assert np.allclose(y_spawn["energy"].numpy(), y_ref["energy"].numpy())
