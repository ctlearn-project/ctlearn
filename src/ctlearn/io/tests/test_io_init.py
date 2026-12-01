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
