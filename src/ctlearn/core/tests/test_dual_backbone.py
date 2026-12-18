"""Tests for DualBackboneResNet in PyTorch and Keras."""

import keras
import keras_hexagdly as hgly
import numpy as np
import pytest
import pytorch_hexagdly as phgly
import torch
import torch.nn as nn

import ctlearn.core.keras.model  # noqa: F401
import ctlearn.core.pytorch.model  # noqa: F401
from ctlearn.core.keras.model import KerasDualBackboneResNet
from ctlearn.core.model import CTLearnModel, DualBackboneResNet
from ctlearn.core.pytorch.model import PyTorchDualBackboneResNet
from ctlearn.tools.utils import (
    get_lst1_subarray_description,
    model_conv_backend,
    validate_conv_backend,
)

TINY_KWARGS = {
    "init_padding": 1,
    "init_layer": {"filters": 8, "kernel_size": 3, "strides": 2},
    "init_max_pool": None,
    "residual_block_type": "basic",
    "norm_type": "batchnorm",
    "branch_architecture": [
        {"filters": 8, "blocks": 1},
        {"filters": 16, "blocks": 1},
    ],
    "fusion_filters": 16,
    "architecture": [{"filters": 32, "blocks": 1}],
    "attention_mechanism": "Dual-SE",
    "attention_reduction_ratio": 4,
    "head_layers": {
        "type": [16, 2],
        "energy": [16, 1],
        "cameradirection": [16, 2],
        "skydirection": [16, 2],
    },
    "head_activation_function": {
        "type": "relu",
        "energy": "relu",
        "cameradirection": "tanh",
        "skydirection": "tanh",
    },
}


@pytest.mark.parametrize(
    "tasks",
    [["type"], ["energy"], ["cameradirection"], ["type", "energy", "cameradirection"]],
)
def test_dual_backbone_forward_shapes_and_raw_logits_pytorch(tasks):
    """PyTorchDualBackboneResNet produces expected shapes and unbounded raw logits."""
    torch.manual_seed(0)
    kwargs = dict(TINY_KWARGS, use_pointing=True, pointing_dim=4)
    wrapper = PyTorchDualBackboneResNet(input_shape=(2, 32, 32), tasks=tasks, **kwargs)
    wrapper.model.eval()
    x = torch.randn(4, 2, 32, 32)
    pnt = torch.randn(4, 4)

    with torch.no_grad():
        preds, feats = wrapper.model(x, pointing=pnt)

    assert feats.shape == (4, 32)
    if tasks == ["type"]:
        assert isinstance(preds, torch.Tensor)
        assert preds.shape == (4, 2)
        assert torch.isfinite(preds).all()
    else:
        assert isinstance(preds, dict)
        for task in tasks:
            expected_dim = 1 if task == "energy" else 2
            assert preds[task].shape == (4, expected_dim)
            assert torch.isfinite(preds[task]).all()

    # Guard against Swish/ReLU clamping negative logits (regression guard vs DoubleBBEfficientNet)
    if "type" in tasks:
        head_key = wrapper.logits_head._task_mapping["type"]
        final_linear = wrapper.logits_head.heads[head_key][-1]
        with torch.no_grad():
            final_linear.bias.fill_(-5.0)
            final_linear.weight.zero_()
            forced_logits, _ = wrapper.model(x, pointing=pnt)
        t_logits = forced_logits if tasks == ["type"] else forced_logits["type"]
        assert torch.all(t_logits < -4.5)


@pytest.mark.parametrize(
    "tasks", [["type"], ["energy"], ["type", "energy", "cameradirection"]]
)
def test_dual_backbone_forward_shapes_and_raw_logits_keras(tasks):
    """KerasDualBackboneResNet produces expected shapes and probability/regression outputs."""
    rng = np.random.default_rng(1)
    kwargs = dict(TINY_KWARGS, use_pointing=True, pointing_dim=4)
    wrapper = KerasDualBackboneResNet(input_shape=(32, 32, 2), tasks=tasks, **kwargs)
    x = rng.normal(size=(4, 32, 32, 2)).astype(np.float32)
    pnt = rng.normal(size=(4, 4)).astype(np.float32)

    preds = wrapper.model.predict([x, pnt], verbose=0)
    if tasks == ["type"]:
        assert preds.shape == (4, 2)
        np.testing.assert_allclose(preds.sum(axis=-1), np.ones(4), atol=1e-5)
    else:
        assert isinstance(preds, dict)
        for task in tasks:
            expected_dim = 1 if task == "energy" else 2
            assert preds[task].shape == (4, expected_dim)
            assert np.all(np.isfinite(preds[task]))
        if "type" in tasks:
            np.testing.assert_allclose(
                preds["type"].sum(axis=-1), np.ones(4), atol=1e-5
            )

    # Raw pre-softmax logits in Keras can also be strongly negative (unlike Swish-clamped DoubleBBEfficientNet)
    if "type" in tasks:
        type_dense = wrapper.model.get_layer("type")
        w_shape = type_dense.get_weights()[0].shape
        type_dense.set_weights(
            [
                np.zeros(w_shape, dtype=np.float32),
                np.array([-5.0, -5.0], dtype=np.float32),
            ]
        )
        logit_probe = keras.Model(
            inputs=wrapper.model.inputs, outputs=type_dense.output
        )
        raw_logits = logit_probe.predict([x, pnt], verbose=0)
        assert np.all(raw_logits < -4.5)


def test_pytorch_all_parameters_receive_gradients():
    """Verify zero dead/unused parameters across both streams, gates, fusion, shared stage, pointing, and heads."""
    torch.manual_seed(7)
    tasks = ["type", "energy", "cameradirection"]
    wrapper = PyTorchDualBackboneResNet(
        input_shape=(2, 32, 32),
        tasks=tasks,
        use_pointing=True,
        pointing_dim=4,
        fusion_type="gated_concat",
        cross_gating=True,
        **TINY_KWARGS,
    )
    wrapper.model.train()
    opt = torch.optim.SGD(wrapper.model.parameters(), lr=1e-1)

    for step in range(2):
        opt.zero_grad()
        x = torch.randn(6, 2, 32, 32)
        pnt = torch.randn(6, 4)
        preds, _ = wrapper.model(x, pointing=pnt)
        loss = (
            nn.functional.cross_entropy(preds["type"], torch.randint(0, 2, (6,)))
            + preds["energy"].pow(2).mean()
            + preds["cameradirection"].pow(2).mean()
        )
        loss.backward()
        if step == 0:
            missing_grad = [
                n
                for n, p in wrapper.model.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            assert missing_grad == [], f"Unused parameters without grad: {missing_grad}"
        else:
            zero_grad = [
                n
                for n, p in wrapper.model.named_parameters()
                if p.requires_grad
                and (p.grad is None or float(p.grad.abs().sum()) == 0.0)
            ]
            assert zero_grad == [], (
                f"Dead parameters with zero grad after step 1: {zero_grad}"
            )
        opt.step()


def test_activity_mask_distinguishes_zero_timing_in_active_vs_empty_pixels():
    """Timing stream activations differ for peak_time=0.0 when charge>0 vs charge==0 if append_activity_mask=True."""
    # PyTorch check via forward hook on timing_stem
    torch.manual_seed(11)
    pt_wrapper = PyTorchDualBackboneResNet(
        input_shape=(2, 32, 32),
        tasks=["type"],
        append_activity_mask=True,
        **TINY_KWARGS,
    )
    pt_wrapper.model.eval()
    timing_acts = []
    handle = pt_wrapper.backbone_model.timing_stem.register_forward_hook(
        lambda _m, _inp, out: timing_acts.append(out.detach().clone())
    )
    x_empty = torch.zeros(1, 2, 32, 32)
    x_active = torch.zeros(1, 2, 32, 32)
    x_active[:, 0, 12:20, 12:20] = (
        1.0  # charge > 0, peak_time remains identical 0.0 everywhere
    )
    with torch.no_grad():
        pt_wrapper.model(x_empty)
        pt_wrapper.model(x_active)
    handle.remove()
    assert len(timing_acts) == 2
    assert float((timing_acts[1] - timing_acts[0]).abs().max()) > 1e-4

    # Keras check on timing_stem_conv1_relu
    k_wrapper = KerasDualBackboneResNet(
        input_shape=(32, 32, 2),
        tasks=["type"],
        append_activity_mask=True,
        **TINY_KWARGS,
    )
    stem_out_layer = k_wrapper.backbone_model.get_layer(
        f"{k_wrapper.backbone_name}_timing_stem_conv1_relu"
    ).output
    stem_probe = keras.Model(
        inputs=k_wrapper.backbone_model.inputs, outputs=stem_out_layer
    )
    kx_empty = np.zeros((1, 32, 32, 2), dtype=np.float32)
    kx_active = np.zeros((1, 32, 32, 2), dtype=np.float32)
    kx_active[:, 12:20, 12:20, 0] = 1.0
    act0 = stem_probe.predict(kx_empty, verbose=0)
    act1 = stem_probe.predict(kx_active, verbose=0)
    assert float(np.max(np.abs(act1 - act0))) > 1e-4


@pytest.mark.parametrize("fusion_type", ["gated_concat", "concat", "add"])
@pytest.mark.parametrize("cross_gating", [True, False])
@pytest.mark.parametrize("norm_type", ["batchnorm", "groupnorm", None])
@pytest.mark.parametrize("use_pointing", [True, False])
def test_variants_fusion_gating_norm_and_pointing(
    fusion_type, cross_gating, norm_type, use_pointing
):
    """All fusion modes, cross-gating, norm_type, and pointing combinations work in PyTorch & Keras."""
    kwargs = dict(
        TINY_KWARGS,
        fusion_type=fusion_type,
        cross_gating=cross_gating,
        norm_type=norm_type,
        use_pointing=use_pointing,
        pointing_dim=4,
    )
    pt_model = PyTorchDualBackboneResNet(
        input_shape=(2, 32, 32), tasks=["energy"], **kwargs
    )
    pt_model.model.eval()
    x_pt = torch.randn(2, 2, 32, 32)
    with torch.no_grad():
        if use_pointing:
            out_pt, _ = pt_model.model(x_pt, pointing=torch.randn(2, 4))
        else:
            out_pt, _ = pt_model.model(x_pt)
    assert out_pt["energy"].shape == (2, 1)

    k_model = KerasDualBackboneResNet(
        input_shape=(32, 32, 2), tasks=["energy"], **kwargs
    )
    x_k = np.random.default_rng(3).normal(size=(2, 32, 32, 2)).astype(np.float32)
    if use_pointing:
        out_k = k_model.model.predict(
            [x_k, np.ones((2, 4), dtype=np.float32)], verbose=0
        )
    else:
        out_k = k_model.model.predict(x_k, verbose=0)
    assert out_k["energy"].shape == (2, 1)


def test_mono_and_stacked_stereo_channel_splits_and_validation():
    """Supports mono (C=2), stacked stereo (C=8 even/odd), custom splits, and rejects C=1."""
    pt_mono = PyTorchDualBackboneResNet(
        input_shape=(2, 32, 32), tasks=["type"], **TINY_KWARGS
    )
    assert pt_mono.backbone_model.charge_idx.tolist() == [0]
    assert pt_mono.backbone_model.timing_idx.tolist() == [1]

    pt_stereo = PyTorchDualBackboneResNet(
        input_shape=(8, 32, 32), tasks=["type"], **TINY_KWARGS
    )
    assert pt_stereo.backbone_model.charge_idx.tolist() == [0, 2, 4, 6]
    assert pt_stereo.backbone_model.timing_idx.tolist() == [1, 3, 5, 7]
    out_st, _ = pt_stereo.model(torch.randn(2, 8, 32, 32))
    assert out_st.shape == (2, 2)

    k_stereo = KerasDualBackboneResNet(
        input_shape=(32, 32, 8), tasks=["type"], **TINY_KWARGS
    )
    assert k_stereo.model.predict(
        np.zeros((2, 32, 32, 8), dtype=np.float32), verbose=0
    ).shape == (2, 2)

    # Asymmetric explicit channel split (2 charge channels + 1 timing channel)
    pt_asym = PyTorchDualBackboneResNet(
        input_shape=(3, 32, 32),
        tasks=["energy"],
        charge_channels=[0, 1],
        timing_channels=[2],
        **TINY_KWARGS,
    )
    out_asym, _ = pt_asym.model(torch.randn(2, 3, 32, 32))
    assert out_asym["energy"].shape == (2, 1)

    with pytest.raises(ValueError, match="at least 2 input channels"):
        PyTorchDualBackboneResNet(
            input_shape=(1, 32, 32), tasks=["type"], **TINY_KWARGS
        )

    with pytest.raises(
        ValueError, match="Both 'charge_channels' and 'timing_channels'"
    ):
        PyTorchDualBackboneResNet(
            input_shape=(4, 32, 32),
            tasks=["type"],
            charge_channels=[0, 2],
            **TINY_KWARGS,
        )

    with pytest.raises(ValueError, match="out of bounds"):
        KerasDualBackboneResNet(
            input_shape=(32, 32, 2),
            tasks=["type"],
            charge_channels=[0],
            timing_channels=[5],
            **TINY_KWARGS,
        )


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("conv_backend", ["square", "hexagdly"])
def test_conv_backend_square_and_hexagdly(framework, conv_backend):
    """Both square and hexagdly conv backends build, pass validate_conv_backend, and run."""
    from dl1_data_handler.core.mapper.image import ImageMapper

    subarray = get_lst1_subarray_description()
    geometry = subarray.tel[1].camera.geometry
    mapper_name = "HexagdlyMapper" if conv_backend == "hexagdly" else "BilinearMapper"
    mapper = ImageMapper.from_name(mapper_name, geometry=geometry, subarray=subarray)

    kwargs = dict(TINY_KWARGS, conv_backend=conv_backend, attention_mechanism=None)
    if framework == "PyTorch":
        shape = (2, mapper.image_shape, mapper.image_shape)
        wrapper = PyTorchDualBackboneResNet(input_shape=shape, tasks=["type"], **kwargs)
        assert model_conv_backend(wrapper.model) == conv_backend
        assert validate_conv_backend(
            {"LSTCam": mapper}, model_conv_backend(wrapper.model)
        )
        if conv_backend == "hexagdly":
            assert any(
                isinstance(m, phgly.Conv2d) for m in wrapper.backbone_model.modules()
            )
            assert not any(
                isinstance(m, nn.Conv2d) for m in wrapper.backbone_model.modules()
            )
        out, _ = wrapper.model(torch.randn(2, *shape))
        assert out.shape == (2, 2)
    else:
        shape = (mapper.image_shape, mapper.image_shape, 2)
        wrapper = KerasDualBackboneResNet(input_shape=shape, tasks=["type"], **kwargs)
        assert model_conv_backend(wrapper.model) == conv_backend
        assert validate_conv_backend(
            {"LSTCam": mapper}, model_conv_backend(wrapper.model)
        )
        if conv_backend == "hexagdly":
            assert any(
                isinstance(layer, hgly.Conv2d)
                for layer in wrapper.backbone_model.layers
            )
            assert not any(
                isinstance(layer, keras.layers.Conv2D)
                for layer in wrapper.backbone_model.layers
            )
        out = wrapper.model.predict(np.zeros((2, *shape), dtype=np.float32), verbose=0)
        assert out.shape == (2, 2)


@pytest.mark.parametrize("use_pointing", [False, True])
def test_save_load_roundtrip_pytorch_and_keras(tmp_path, use_pointing):
    """Save and reload PyTorch (.pth) and Keras (.keras, safe_mode=True) models cleanly."""
    rng = np.random.default_rng(19)
    kwargs = dict(TINY_KWARGS, use_pointing=use_pointing, pointing_dim=4)

    # PyTorch round-trip
    pt_wrapper = PyTorchDualBackboneResNet(
        input_shape=(2, 32, 32), tasks=["type", "energy"], **kwargs
    )
    pt_wrapper.model.eval()
    pt_path = tmp_path / f"dbb_pt_{use_pointing}.pth"
    torch.save(pt_wrapper.model, pt_path)
    pt_loaded = torch.load(pt_path, map_location="cpu", weights_only=False).eval()

    x_pt = torch.from_numpy(rng.normal(size=(3, 2, 32, 32)).astype(np.float32))
    pnt_pt = torch.from_numpy(rng.normal(size=(3, 4)).astype(np.float32))
    with torch.no_grad():
        ref_out, _ = (
            pt_wrapper.model(x_pt, pointing=pnt_pt)
            if use_pointing
            else pt_wrapper.model(x_pt)
        )
        got_out, _ = (
            pt_loaded(x_pt, pointing=pnt_pt) if use_pointing else pt_loaded(x_pt)
        )
    for k in ref_out:
        np.testing.assert_allclose(got_out[k].numpy(), ref_out[k].numpy(), atol=1e-6)

    # Keras safe_mode=True round-trip
    k_wrapper = KerasDualBackboneResNet(
        input_shape=(32, 32, 2), tasks=["type", "energy"], **kwargs
    )
    k_path = tmp_path / f"dbb_k_{use_pointing}.keras"
    k_wrapper.model.save(k_path)
    k_loaded = keras.saving.load_model(k_path, safe_mode=True)

    x_k = rng.normal(size=(3, 32, 32, 2)).astype(np.float32)
    pnt_k = rng.normal(size=(3, 4)).astype(np.float32)
    inputs_k = [x_k, pnt_k] if use_pointing else x_k
    k_ref = k_wrapper.model.predict(inputs_k, verbose=0)
    k_got = k_loaded.predict(inputs_k, verbose=0)
    for k in k_ref:
        np.testing.assert_allclose(k_got[k], k_ref[k], atol=1e-5)


def test_ctlearn_model_registry_resolution():
    """CTLearnModel.from_name instantiates PyTorchDualBackboneResNet and KerasDualBackboneResNet."""
    assert issubclass(PyTorchDualBackboneResNet, DualBackboneResNet)
    assert issubclass(KerasDualBackboneResNet, DualBackboneResNet)

    pt = CTLearnModel.from_name(
        "PyTorchDualBackboneResNet",
        input_shape=(2, 32, 32),
        tasks=["type"],
        **TINY_KWARGS,
    )
    kr = CTLearnModel.from_name(
        "KerasDualBackboneResNet",
        input_shape=(32, 32, 2),
        tasks=["type"],
        **TINY_KWARGS,
    )
    assert isinstance(pt, PyTorchDualBackboneResNet)
    assert isinstance(kr, KerasDualBackboneResNet)
