"""
ctlearn data input/output functionalities
"""

from importlib import import_module

__all__ = [
    "CameraAugmentation",
    "KerasSequence",
    "PyTorchDataset",
]

_LAZY_MODULES = {
    "CameraAugmentation": ".augmentation",
    "KerasSequence": ".keras.sequence",
    "PyTorchDataset": ".pytorch.dataset",
}


def __getattr__(name):
    """
    Dynamically retrieve and return the requested attribute from the module.
    """
    try:
        module_name = _LAZY_MODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = import_module(module_name, __name__)
    return getattr(module, name)
