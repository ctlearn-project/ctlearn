import importlib

import pytest

import ctlearn.core as core


@pytest.mark.parametrize(
    ("name", "module_name"),
    [
        ("ConvBackend", "ctlearn.core.model"),
        ("CTLearnModel", "ctlearn.core.model"),
        ("SingleCNN", "ctlearn.core.model"),
        ("ResNet", "ctlearn.core.model"),
        ("LoadedModel", "ctlearn.core.model"),
        ("build_fully_connect_keras_head", "ctlearn.core.keras.model"),
        ("KerasSingleCNN", "ctlearn.core.keras.model"),
        ("KerasResNet", "ctlearn.core.keras.model"),
        ("KerasLoadedModel", "ctlearn.core.keras.model"),
        ("dual_squeeze_excite_block", "ctlearn.core.keras.attention"),
        ("channel_squeeze_excite_block", "ctlearn.core.keras.attention"),
        ("spatial_squeeze_excite_block", "ctlearn.core.keras.attention"),
        ("BasicBlock", "ctlearn.core.pytorch.model"),
        ("BottleneckBlock", "ctlearn.core.pytorch.model"),
        ("MultiFullyConnectedHead", "ctlearn.core.pytorch.model"),
        ("build_fully_connect_pytorch_head", "ctlearn.core.pytorch.model"),
        ("PyTorchSingleCNN", "ctlearn.core.pytorch.model"),
        ("PyTorchResNet", "ctlearn.core.pytorch.model"),
        ("PyTorchLoadedModel", "ctlearn.core.pytorch.model"),
        ("DualSqueezeExciteBlock", "ctlearn.core.pytorch.attention"),
        ("ChannelSqueezeExciteBlock", "ctlearn.core.pytorch.attention"),
        ("SpatialSqueezeExciteBlock", "ctlearn.core.pytorch.attention"),
    ],
)
def test_lazy_core_exports(name, module_name):
    implementation = importlib.import_module(module_name)

    assert getattr(core, name) is getattr(implementation, name)


def test_unknown_core_export_raises_attribute_error():
    with pytest.raises(AttributeError, match="unknown_core_export"):
        core.unknown_core_export


def test_core_utils_reexports_get_stereo_group_keys():
    from ctlearn.core.utils import __all__ as core_utils_all
    from ctlearn.core.utils import get_stereo_group_keys as core_get_stereo_group_keys
    from ctlearn.io.utils import get_stereo_group_keys as io_get_stereo_group_keys

    assert core_utils_all == ["get_stereo_group_keys"]
    assert core_get_stereo_group_keys is io_get_stereo_group_keys
