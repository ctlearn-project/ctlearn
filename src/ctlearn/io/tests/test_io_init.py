import importlib

import pytest

import ctlearn.io as io


@pytest.mark.parametrize(
    ("name", "module_name"),
    [
        ("KerasSequence", "ctlearn.io.keras.sequence"),
        ("PyTorchDataset", "ctlearn.io.pytorch.dataset"),
    ],
)
def test_lazy_io_exports(name, module_name):
    implementation = importlib.import_module(module_name)

    assert getattr(io, name) is getattr(implementation, name)


def test_unknown_io_export_raises_attribute_error():
    with pytest.raises(AttributeError, match="unknown_io_export"):
        io.unknown_io_export


def test_get_stereo_group_keys():
    from dl1_data_handler.io.reader.base import ProcessType

    from ctlearn.io.utils import get_stereo_group_keys

    assert get_stereo_group_keys(ProcessType.Observation) == [
        "obs_id",
        "event_id",
        "file_index",
        "tel_type_id",
    ]
    assert get_stereo_group_keys(ProcessType.Simulation) == [
        "obs_id",
        "event_id",
        "file_index",
        "tel_type_id",
        "true_shower_primary_class",
    ]
