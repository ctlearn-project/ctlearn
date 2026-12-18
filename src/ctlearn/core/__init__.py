"""
ctlearn core functionalities
"""

from importlib import import_module

__all__ = [
    "ConvBackend",
    "CTLearnModel",
    "SingleCNN",
    "ResNet",
    "DualBackboneResNet",
    "LoadedModel",
    "build_fully_connect_keras_head",
    "KerasConvBackend",
    "KerasSingleCNN",
    "KerasResNet",
    "KerasDualBackboneResNet",
    "KerasLoadedModel",
    "dual_squeeze_excite_block",
    "channel_squeeze_excite_block",
    "spatial_squeeze_excite_block",
    "BasicBlock",
    "BottleneckBlock",
    "PointingConditioner",
    "CrossBranchGate2d",
    "GatedBimodalFusion2d",
    "DualBackboneResNetBackbone",
    "MultiFullyConnectedHead",
    "build_fully_connect_pytorch_head",
    "PyTorchConvBackend",
    "PyTorchSingleCNN",
    "PyTorchResNet",
    "PyTorchDualBackboneResNet",
    "PyTorchLoadedModel",
    "DualSqueezeExciteBlock",
    "ChannelSqueezeExciteBlock",
    "SpatialSqueezeExciteBlock",
]

_LAZY_MODULES = {
    **dict.fromkeys(
        (
            "ConvBackend",
            "CTLearnModel",
            "SingleCNN",
            "ResNet",
            "DualBackboneResNet",
            "LoadedModel",
        ),
        ".model",
    ),
    **dict.fromkeys(
        (
            "build_fully_connect_keras_head",
            "KerasConvBackend",
            "KerasSingleCNN",
            "KerasResNet",
            "KerasDualBackboneResNet",
            "KerasLoadedModel",
        ),
        ".keras.model",
    ),
    **dict.fromkeys(
        (
            "dual_squeeze_excite_block",
            "channel_squeeze_excite_block",
            "spatial_squeeze_excite_block",
        ),
        ".keras.attention",
    ),
    **dict.fromkeys(
        (
            "BasicBlock",
            "BottleneckBlock",
            "PointingConditioner",
            "CrossBranchGate2d",
            "GatedBimodalFusion2d",
            "DualBackboneResNetBackbone",
            "MultiFullyConnectedHead",
            "build_fully_connect_pytorch_head",
            "PyTorchConvBackend",
            "PyTorchSingleCNN",
            "PyTorchResNet",
            "PyTorchDualBackboneResNet",
            "PyTorchLoadedModel",
        ),
        ".pytorch.model",
    ),
    **dict.fromkeys(
        (
            "DualSqueezeExciteBlock",
            "ChannelSqueezeExciteBlock",
            "SpatialSqueezeExciteBlock",
        ),
        ".pytorch.attention",
    ),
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
