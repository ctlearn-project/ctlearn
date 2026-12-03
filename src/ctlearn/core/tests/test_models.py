import keras
import numpy as np
import pytest
import torch
from torch import nn

from ctlearn.core.keras.model import KerasLoadedModel, KerasResNet, KerasSingleCNN
from ctlearn.core.pytorch.model import (
    BasicBlock,
    BottleneckBlock,
    FullModelPipeline,
    PyTorchLoadedModel,
    PyTorchResNet,
    PyTorchSingleCNN,
)

rng = np.random.default_rng(42)


@pytest.fixture
def common_config():
    return {
        "tasks": ["type", "energy", "cameradirection"],
        "input_shape_keras": (110, 110, 2),  # (H, W, C)
        "input_shape_pytorch": (2, 110, 110),  # (C, H, W)
        "kwargs": {
            "head_layers": {
                "type": [64, 2],
                "energy": [64, 1],
                "cameradirection": [64, 2],
            },
            "head_activation_function": {
                "type": "relu",
                "energy": "relu",
                "cameradirection": "tanh",
            },
        },
    }


@pytest.mark.parametrize("batchnorm", [True, False])
@pytest.mark.parametrize(
    "attention",
    [
        {"mechanism": None},
        {"mechanism": "Channel-SE", "reduction_ratio": 8},
        {"mechanism": "Spatial-SE"},
        {"mechanism": "Dual-SE", "reduction_ratio": 32},
    ],
)
def test_SingleCNN_model_structure_parity(common_config, batchnorm, attention):
    """Verify that Keras and PyTorch models have matching layer counts and weight shapes."""
    tasks = common_config["tasks"]
    kwargs = common_config["kwargs"].copy()
    kwargs["architecture"] = [
        {"filters": 32, "kernel_size": 2, "number": 1},
        {"filters": 64, "kernel_size": 3, "number": 4},
        {"filters": 128, "kernel_size": 2, "number": 2},
        {"filters": 128, "kernel_size": 3, "number": 1},
    ]
    kwargs["batchnorm"] = batchnorm
    kwargs["attention_mechanism"] = attention["mechanism"]
    if "reduction_ratio" in attention:
        kwargs["attention_reduction_ratio"] = attention["reduction_ratio"]

    for task in tasks:
        keras_wrapper = KerasSingleCNN(
            input_shape=common_config["input_shape_keras"], tasks=[task], **kwargs
        )
        torch_wrapper = PyTorchSingleCNN(
            input_shape=common_config["input_shape_pytorch"], tasks=[task], **kwargs
        )
        # Collect all the layers from the Keras-based model
        keras_layers = [
            layer.get_weights()[0].shape
            for layer in keras_wrapper.backbone_model.layers
            if isinstance(
                layer,
                (
                    keras.layers.Conv2D,
                    keras.layers.Dense,
                    keras.layers.BatchNormalization,
                ),
            )
        ]
        # Collect also the dense layers from the head
        keras_layers.extend(
            [
                layer.get_weights()[0].shape
                for layer in keras_wrapper.model.layers
                if isinstance(layer, keras.layers.Dense) and task in layer.name
            ]
        )
        # Collect all the layers from the PyTorch-based model
        # Note different shapes (PyTorch format: Out, In, H, W -> Keras: H, W, In, Out)
        torch_layers = []
        for m in torch_wrapper.backbone_model.modules():
            if isinstance(m, torch.nn.Conv2d):
                # PyTorch format: (Out, In, H, W) -> Keras format: (H, W, In, Out)
                torch_layers.append(
                    (
                        m.weight.shape[2],
                        m.weight.shape[3],
                        m.weight.shape[1],
                        m.weight.shape[0],
                    )
                )
            elif isinstance(m, torch.nn.Linear):
                torch_layers.append((m.weight.shape[1], m.weight.shape[0]))
            elif isinstance(m, torch.nn.BatchNorm2d):
                # BatchNorm parameters are 1D (gamma/beta/running stats)
                torch_layers.append((m.weight.shape[0],))
        # Collect also the linear layers from the head
        internal_key = torch_wrapper.logits_head._task_mapping[task]
        p_head_module = torch_wrapper.logits_head.heads[internal_key]
        torch_layers.extend(
            [
                (m.weight.shape[1], m.weight.shape[0])
                for m in p_head_module
                if isinstance(m, torch.nn.Linear)
            ]
        )
        # Assert structural length and individual weight shape alignment
        assert len(keras_layers) == len(torch_layers), (
            f"Layer count mismatch: Keras has {len(keras_layers)}, PyTorch has {len(torch_layers)}"
        )
        for idx, (k_shape, p_shape) in enumerate(zip(keras_layers, torch_layers)):
            assert k_shape == p_shape, (
                f"Shape mismatch at layer {idx}: Keras shape {k_shape} vs PyTorch mapped shape {p_shape}"
            )


@pytest.mark.parametrize("block_type", ["basic", "bottleneck"])
@pytest.mark.parametrize(
    "first_layers",
    [
        {"init_layer": None, "init_max_pool": None},
        {
            "init_layer": {"filters": 8, "kernel_size": 7, "strides": 2},
            "init_max_pool": {"size": 3, "strides": 2},
        },
    ],
)
@pytest.mark.parametrize(
    "attention",
    [
        {"mechanism": None},
        {"mechanism": "Channel-SE", "reduction_ratio": 8},
        {"mechanism": "Spatial-SE"},
        {"mechanism": "Dual-SE", "reduction_ratio": 32},
    ],
)
def test_ResNet_model_structure_parity(
    common_config, block_type, first_layers, attention
):
    """Verify that Keras and PyTorch models have matching layer counts and weight shapes."""
    tasks = common_config["tasks"]
    kwargs = common_config["kwargs"].copy()
    kwargs["init_layer"] = first_layers["init_layer"]
    kwargs["init_max_pool"] = first_layers["init_max_pool"]
    kwargs["residual_block_type"] = block_type
    kwargs["architecture"] = [
        {"filters": 16, "blocks": 2},
        {"filters": 48, "blocks": 3},
        {"filters": 48, "blocks": 4},
        {"filters": 96, "blocks": 2},
    ]
    kwargs["attention_mechanism"] = attention["mechanism"]
    if "reduction_ratio" in attention:
        kwargs["attention_reduction_ratio"] = attention["reduction_ratio"]

    for task in tasks:
        keras_wrapper = KerasResNet(
            input_shape=common_config["input_shape_keras"], tasks=[task], **kwargs
        )
        torch_wrapper = PyTorchResNet(
            input_shape=common_config["input_shape_pytorch"], tasks=[task], **kwargs
        )
        # 1. Collect Keras backbone weight shapes (Conv2D / Dense)
        keras_layers = [
            layer.get_weights()[0].shape
            for layer in keras_wrapper.backbone_model.layers
            if hasattr(layer, "weights")
            and layer.weights
            and isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))
        ]

        # 2. Collect PyTorch backbone weight shapes in strict sequential block order
        torch_layers = []
        # Catch initial standalone stem conv if present
        if hasattr(torch_wrapper.backbone_model, "init_layer") and isinstance(
            torch_wrapper.backbone_model.init_layer, nn.Conv2d
        ):
            c = torch_wrapper.backbone_model.init_layer
            torch_layers.append(
                (c.kernel_size[0], c.kernel_size[1], c.in_channels, c.out_channels)
            )
        # Iterate through stages and blocks sequentially
        for module in torch_wrapper.backbone_model.modules():
            # Detect both BasicBlock and BottleneckBlock
            if hasattr(module, "conv1") and hasattr(module, "conv2"):
                # conv1
                c1 = module.conv1
                torch_layers.append(
                    (
                        c1.kernel_size[0],
                        c1.kernel_size[1],
                        c1.in_channels,
                        c1.out_channels,
                    )
                )
                # conv2
                c2 = module.conv2
                torch_layers.append(
                    (
                        c2.kernel_size[0],
                        c2.kernel_size[1],
                        c2.in_channels,
                        c2.out_channels,
                    )
                )
                # conv3 (Bottleneck only)
                if hasattr(module, "conv3"):
                    c3 = module.conv3
                    torch_layers.append(
                        (
                            c3.kernel_size[0],
                            c3.kernel_size[1],
                            c3.in_channels,
                            c3.out_channels,
                        )
                    )
                # Attention layer (if present)
                if hasattr(module, "attn_layer") and module.attn_layer is not None:
                    # Inspect linear/conv layers inside the SE block (e.g. Channel-SE / Dual-SE / Spatial-SE)
                    for attn_submodule in module.attn_layer.modules():
                        if isinstance(attn_submodule, nn.Linear):
                            torch_layers.append(
                                (
                                    attn_submodule.weight.shape[1],
                                    attn_submodule.weight.shape[0],
                                )
                            )
                        elif isinstance(attn_submodule, nn.Conv2d):
                            torch_layers.append(
                                (
                                    attn_submodule.kernel_size[0],
                                    attn_submodule.kernel_size[1],
                                    attn_submodule.in_channels,
                                    attn_submodule.out_channels,
                                )
                            )
                # shortcut projection (if present and not Identity)
                if isinstance(module.shortcut, nn.Conv2d):
                    sc = module.shortcut
                    torch_layers.append(
                        (
                            sc.kernel_size[0],
                            sc.kernel_size[1],
                            sc.in_channels,
                            sc.out_channels,
                        )
                    )
            # Catch initial stem Conv2d (if present as direct child of backbone_model)
            elif (
                isinstance(module, nn.Conv2d)
                and module in torch_wrapper.backbone_model.children()
            ):
                torch_layers.insert(
                    0,
                    (
                        module.kernel_size[0],
                        module.kernel_size[1],
                        module.in_channels,
                        module.out_channels,
                    ),
                )

        # 3. Append task heads
        keras_layers.extend(
            [
                layer.get_weights()[0].shape
                for layer in keras_wrapper.model.layers
                if isinstance(layer, keras.layers.Dense) and task in layer.name
            ]
        )

        internal_key = torch_wrapper.logits_head._task_mapping[task]
        p_head_module = torch_wrapper.logits_head.heads[internal_key]
        torch_layers.extend(
            [
                (m.weight.shape[1], m.weight.shape[0])
                for m in p_head_module
                if isinstance(m, nn.Linear)
            ]
        )
        # Assert structural length and individual weight shape alignment
        assert len(keras_layers) == len(torch_layers), (
            f"Layer count mismatch: Keras has {len(keras_layers)}, PyTorch has {len(torch_layers)}"
        )
        for idx, (k_shape, p_shape) in enumerate(zip(keras_layers, torch_layers)):
            assert k_shape == p_shape, (
                f"Shape mismatch at layer {idx}: Keras shape {k_shape} vs PyTorch mapped shape {p_shape}"
            )


@pytest.mark.parametrize("init_padding", [0, 1, 2])
def test_SingleCNN_init_padding_parity(init_padding):
    """Verify SingleCNN applies initial zero padding consistently in Keras and PyTorch."""
    input_shape_keras = (30, 30, 2)
    input_shape_pytorch = (2, 30, 30)
    kwargs = {
        "init_padding": init_padding,
        "architecture": [{"filters": 4, "kernel_size": 3, "number": 1}],
        "attention_mechanism": None,
        "head_layers": {"energy": [8, 1]},
        "head_activation_function": {"energy": "relu"},
    }

    keras_wrapper = KerasSingleCNN(
        input_shape=input_shape_keras, tasks=["energy"], **kwargs
    )
    torch_wrapper = PyTorchSingleCNN(
        input_shape=input_shape_pytorch, tasks=["energy"], **kwargs
    )

    k_pad_layers = [
        layer
        for layer in keras_wrapper.backbone_model.layers
        if isinstance(layer, keras.layers.ZeroPadding2D)
    ]
    p_pad_layers = [
        m for m in torch_wrapper.backbone_model.modules() if isinstance(m, nn.ZeroPad2d)
    ]

    if init_padding > 0:
        assert len(k_pad_layers) == 1
        assert len(p_pad_layers) == 1
        assert k_pad_layers[0].padding == (
            (init_padding, init_padding),
            (init_padding, init_padding),
        )
        assert p_pad_layers[0].padding == (
            init_padding,
            init_padding,
            init_padding,
            init_padding,
        )
        expected_spatial = 30 + 2 * init_padding
        assert k_pad_layers[0].output.shape[1:3] == (expected_spatial, expected_spatial)
    else:
        assert not k_pad_layers
        assert not p_pad_layers

    x_k = np.zeros((2, *input_shape_keras), dtype=np.float32)
    x_p = torch.zeros((2, *input_shape_pytorch), dtype=torch.float32)
    k_out = keras_wrapper.model.predict(x_k, verbose=0)
    torch_wrapper.model.eval()
    with torch.no_grad():
        p_out, _ = torch_wrapper.model(x_p)
    assert k_out["energy"].shape == (2, 1)
    assert p_out["energy"].shape == (2, 1)


def test_pytorch_bottleneck_block_bias_parity_and_legacy_checkpoint(tmp_path):
    """Verify BottleneckBlock uses bias=True like BasicBlock and still loads legacy bias=False checkpoints."""
    basic = BasicBlock(in_channels=4, out_channels=8, stride=2, conv_shortcut=True)
    bottleneck = BottleneckBlock(
        in_channels=4, base_filters=4, stride=2, conv_shortcut=True
    )

    for module in (basic, bottleneck):
        convs = [m for m in module.modules() if isinstance(m, nn.Conv2d)]
        assert convs
        assert all(conv.bias is not None for conv in convs)

    # Simulate a pre-fix checkpoint saved with bias=False on BottleneckBlock convs
    legacy = PyTorchResNet(
        input_shape=(2, 16, 16),
        tasks=["energy"],
        residual_block_type="bottleneck",
        architecture=[{"filters": 4, "blocks": 1}],
        attention_mechanism=None,
        head_layers={"energy": [8, 1]},
        head_activation_function={"energy": "relu"},
    )
    for mod in legacy.model.modules():
        if isinstance(mod, BottleneckBlock):
            for attr in ("shortcut", "conv1", "conv2", "conv3"):
                conv = getattr(mod, attr)
                if isinstance(conv, nn.Conv2d):
                    conv.bias = None
                    conv.register_parameter("bias", None)

    ckpt_path = tmp_path / "legacy_bottleneck.pth"
    torch.save(
        {"model": legacy.model, "model_state_dict": legacy.model.state_dict()},
        ckpt_path,
    )

    loaded = PyTorchLoadedModel(
        input_shape=(2, 16, 16),
        tasks=["energy"],
        load_model_from=ckpt_path,
        overwrite_head=False,
    )
    loaded.model.eval()
    with torch.no_grad():
        logits, _ = loaded.model(torch.zeros(2, 2, 16, 16))
    assert logits["energy"].shape == (2, 1)


@pytest.mark.parametrize("overwrite_head", [True, False])
@pytest.mark.parametrize("trainable_backbone", [True, False])
def test_keras_loaded_model_overwrite_head_and_trainability(
    tmp_path, overwrite_head, trainable_backbone
):
    """Verify KerasLoadedModel supports overwrite_head and trainable_backbone."""
    input_shape = (24, 24, 2)
    base = KerasSingleCNN(
        input_shape=input_shape,
        tasks=["type"],
        architecture=[{"filters": 4, "kernel_size": 3, "number": 1}],
        attention_mechanism=None,
        head_layers={"type": [8, 2]},
        head_activation_function={"type": "relu"},
    )
    model_path = tmp_path / "base_model.keras"
    base.model.save(model_path)

    target_tasks = ["energy"] if overwrite_head else ["type"]
    loaded = KerasLoadedModel(
        input_shape=input_shape,
        tasks=target_tasks,
        load_model_from=model_path,
        overwrite_head=overwrite_head,
        trainable_backbone=trainable_backbone,
        head_layers={"energy": [12, 1]},
        head_activation_function={"energy": "relu"},
    )

    x = np.zeros((2, *input_shape), dtype=np.float32)
    preds = loaded.model.predict(x, verbose=0)
    if overwrite_head:
        assert preds["energy"].shape == (2, 1)
    else:
        assert preds.shape == (2, 2)

    backbone_layer = loaded.model.get_layer(index=1)
    assert backbone_layer.trainable is trainable_backbone
    if not trainable_backbone:
        assert all(
            "SingleCNN_block" not in w.path for w in loaded.model.trainable_weights
        )


def test_keras_loaded_model_fallback_and_missing_backbone_error(tmp_path):
    """Verify KerasLoadedModel falls back to index=1 or raises ValueError cleanly."""
    input_shape = (16, 16, 2)
    inner_in = keras.Input(shape=input_shape)
    inner_out = keras.layers.GlobalAveragePooling2D()(
        keras.layers.Conv2D(4, 3, padding="same")(inner_in)
    )
    custom_backbone = keras.Model(inner_in, inner_out, name="custom_encoder")

    outer_in = keras.Input(shape=input_shape)
    outer_out = keras.layers.Dense(2, name="type")(custom_backbone(outer_in))
    outer_model = keras.Model(outer_in, outer_out)
    custom_path = tmp_path / "custom_encoder.keras"
    outer_model.save(custom_path)

    loaded = KerasLoadedModel(
        input_shape=input_shape,
        tasks=["energy"],
        load_model_from=custom_path,
        overwrite_head=True,
        head_layers={"energy": [6, 1]},
        head_activation_function={"energy": "relu"},
    )
    assert loaded.backbone_name == "custom_encoder"
    assert loaded.model.predict(
        np.zeros((2, *input_shape), dtype=np.float32), verbose=0
    )["energy"].shape == (2, 1)

    single_layer_model = keras.Sequential([keras.layers.Dense(2, input_shape=(4,))])
    bad_path = tmp_path / "single_layer.keras"
    single_layer_model.save(bad_path)
    with pytest.raises(ValueError, match="Could not find a backbone layer"):
        KerasLoadedModel(
            input_shape=(4,),
            tasks=["energy"],
            load_model_from=bad_path,
            overwrite_head=True,
            head_layers={"energy": [4, 1]},
        )


@pytest.mark.parametrize("overwrite_head", [True, False])
@pytest.mark.parametrize("trainable_backbone", [True, False])
def test_pytorch_loaded_model_overwrite_head_and_trainability(
    tmp_path, overwrite_head, trainable_backbone
):
    """Verify PyTorchLoadedModel supports overwrite_head and trainable_backbone."""
    input_shape = (2, 24, 24)
    base = PyTorchSingleCNN(
        input_shape=input_shape,
        tasks=["type"],
        architecture=[{"filters": 4, "kernel_size": 3, "number": 1}],
        attention_mechanism=None,
        head_layers={"type": [8, 2]},
        head_activation_function={"type": "relu"},
    )
    model_path = tmp_path / "base_model.pth"
    torch.save(
        {"model": base.model, "model_state_dict": base.model.state_dict()},
        model_path,
    )

    target_tasks = ["energy"] if overwrite_head else ["type"]
    loaded = PyTorchLoadedModel(
        input_shape=input_shape,
        tasks=target_tasks,
        load_model_from=model_path,
        overwrite_head=overwrite_head,
        trainable_backbone=trainable_backbone,
        head_layers={"energy": [12, 1]},
        head_activation_function={"energy": "relu"},
    )

    loaded.model.eval()
    with torch.no_grad():
        out, _ = loaded.model(torch.zeros((2, *input_shape), dtype=torch.float32))
    if overwrite_head:
        assert out["energy"].shape == (2, 1)
    else:
        assert out.shape == (2, 2)

    assert all(
        p.requires_grad is trainable_backbone
        for p in loaded.backbone_model.parameters()
    )
    if overwrite_head:
        assert all(p.requires_grad for p in loaded.logits_head.parameters())


def test_pytorch_loaded_model_standalone_backbone_overwrite_head(tmp_path):
    """Verify PyTorchLoadedModel infers out_features when loading a plain backbone nn.Module."""
    input_shape = (2, 16, 16)
    standalone = nn.Sequential(
        nn.Conv2d(2, 6, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(start_dim=1),
    )
    model_path = tmp_path / "standalone_backbone.pth"
    torch.save(standalone, model_path)

    loaded = PyTorchLoadedModel(
        input_shape=input_shape,
        tasks=["energy"],
        load_model_from=model_path,
        overwrite_head=True,
        head_layers={"energy": [10, 1]},
        head_activation_function={"energy": "relu"},
    )
    assert isinstance(loaded.model, FullModelPipeline)
    loaded.model.eval()
    with torch.no_grad():
        out, _ = loaded.model(torch.zeros((2, *input_shape), dtype=torch.float32))
    assert out["energy"].shape == (2, 1)
