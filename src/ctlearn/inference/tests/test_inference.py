"""Tests for ONNX/TensorRT export, sparse ImageMapperModule, and inference engines."""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import inspect
import json
import os
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import tables
import torch
from astropy.table import join
from ctapipe.core import Provenance, Tool, run_tool
from ctapipe.core.provenance import MissingReferenceMetadata
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.instrument import SubarrayDescription
from ctapipe.instrument.optics import FocalLengthKind
from ctapipe.io import TableLoader, read_table
from ctapipe.io.hdf5dataformat import DL1_TEL_GROUP
from dl1_data_handler.core.mapper.image import ImageMapper
from dl1_data_handler.io.reader.image import get_unmapped_image

from ctlearn.core.pytorch.model import PyTorchResNet, PyTorchSingleCNN
from ctlearn.inference.engines import (
    ONNXInferenceEngine,
    TensorRTInferenceEngine,
    build_trt_engine_from_onnx,
    compute_trt_cache_key,
    get_trt_cache_path,
    load_inference_engine,
    read_engine_metadata,
)
from ctlearn.inference.export import (
    convert_onnx_to_fp16,
    export_keras_to_onnx,
    export_multi_task_to_onnx,
    export_pytorch_to_onnx,
    read_onnx_metadata,
)
from ctlearn.inference.mapper_layer import ImageMapperModule, MultiTaskCTLearnWrapper
from ctlearn.tools.export_model import ExportCTLearnModel
from ctlearn.tools.predict_LST1 import LST1PredictionTool
from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel
from ctlearn.tools.utils import get_lst1_subarray_description

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
requires_onnx = pytest.mark.skipif(
    not (HAS_ONNX and HAS_ONNXRUNTIME),
    reason="Optional dependencies 'onnx' and 'onnxruntime' are required.",
)

_REAL_ENERGY_CKPT_ENV = os.environ.get("CTLEARN_REAL_ENERGY_CKPT")
_REAL_RUN02992_DL1_ENV = os.environ.get("CTLEARN_REAL_LST1_DL1")
REAL_ENERGY_CKPT = Path(_REAL_ENERGY_CKPT_ENV) if _REAL_ENERGY_CKPT_ENV else None
REAL_RUN02992_DL1 = Path(_REAL_RUN02992_DL1_ENV) if _REAL_RUN02992_DL1_ENV else None


def _make_tiny_pytorch_model(
    task: str, n_channels: int = 2, conv_backend: str = "square"
):
    """Build a lightweight PyTorchSingleCNN model for fast unit tests."""
    head_layers = {
        "type": [16, 2],
        "energy": [16, 1],
        "cameradirection": [16, 2],
        "skydirection": [16, 2],
    }
    head_acts = {
        "type": "relu",
        "energy": "relu",
        "cameradirection": "tanh",
        "skydirection": "tanh",
    }
    shape = (
        (n_channels, 55, 55) if conv_backend == "hexagdly" else (n_channels, 110, 110)
    )
    wrapper = PyTorchSingleCNN(
        input_shape=shape,
        tasks=[task],
        architecture=[
            {"filters": 8, "kernel_size": 3, "number": 1},
            {"filters": 16, "kernel_size": 3, "number": 1},
        ],
        head_layers={task: head_layers[task]},
        head_activation_function={task: head_acts[task]},
        attention_mechanism="Channel-SE",
        attention_reduction_ratio=4,
        conv_backend=conv_backend,
    )
    wrapper.model.eval()
    return wrapper.model


def _save_tiny_checkpoint(path: Path, task: str, channels: list[str] | None = None):
    """Save a minimal CTLearn PyTorch checkpoint dictionary to disk."""
    channels = channels or ["cleaned_image", "cleaned_relative_peak_time"]
    model = _make_tiny_pytorch_model(task=task, n_channels=len(channels))
    ckpt = {
        "model": model,
        "model_state_dict": model.state_dict(),
        "ctlearn_config": {
            "TrainCTLearnPyTorchModel": {"reco_tasks": [task]},
            "DLImageReader": {"channels": channels},
        },
    }
    torch.save(ckpt, path)
    return path, model


@pytest.fixture(scope="module")
def lst1_geometry():
    """Bundled LST-1 camera geometry."""
    return get_lst1_subarray_description().tel[1].camera.geometry


@requires_onnx
@pytest.mark.parametrize(
    ("mapper_name", "expected_k"),
    [
        ("BilinearMapper", 3),
        ("NearestNeighborMapper", 1),
        ("OversamplingMapper", 1),
        ("HexagdlyMapper", 1),
        ("BicubicMapper", 12),
        ("AxialMapper", 1),
    ],
)
def test_image_mapper_module_parity_and_memory(
    tmp_path, lst1_geometry, mapper_name, expected_k
):
    """ImageMapperModule reproduces dl1_data_handler mappers within <1e-5 with tiny K-gather tables."""
    mapper = ImageMapper.from_name(mapper_name, geometry=lst1_geometry)
    mod = ImageMapperModule.from_image_mapper(mapper).eval()

    assert mod.k_max == expected_k
    assert mod.indices.dtype == torch.int64
    assert mod.weights.dtype == torch.float32
    assert mod.weights.shape == (mapper.image_shape * mapper.image_shape, expected_k)
    assert mod.indices_2d.shape == mod.weights.shape

    if mapper_name == "BilinearMapper":
        # 110 * 110 * 3 * 4 bytes = 145,200 bytes (~142 KiB vs ~90 MB dense matrix)
        assert mod.weights.numel() * 4 == 145_200

    rng = np.random.default_rng(123)
    raw = rng.normal(size=(5, lst1_geometry.n_pixels, 2)).astype(np.float32)
    ref = mapper.map_image(raw).transpose(0, 3, 1, 2)

    with torch.no_grad():
        got = mod(torch.from_numpy(raw.transpose(0, 2, 1))).numpy()

    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff < 1e-5

    # Standalone ONNX export + dynamic batch ORT check
    onnx_path = tmp_path / f"{mapper_name}.onnx"
    dummy = torch.randn(2, 2, lst1_geometry.n_pixels)
    export_kwargs: dict[str, object] = {
        "opset_version": 17,
        "input_names": ["raw_image"],
        "output_names": ["mapped_image"],
        "dynamic_axes": {
            "raw_image": {0: "batch_size"},
            "mapped_image": {0: "batch_size"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(
        mod,
        (dummy,),
        str(onnx_path),
        **export_kwargs,
    )
    if mapper_name == "BilinearMapper":
        assert onnx_path.stat().st_size < 1_000_000

    engine = ONNXInferenceEngine(onnx_path, providers=["CPUExecutionProvider"])
    _, ort_out = engine.predict(raw.transpose(0, 2, 1))
    assert float(np.max(np.abs(ort_out - ref))) < 1e-5


def test_image_mapper_module_error_guards():
    """Validate ImageMapperModule constructor checks for invalid inputs."""
    with pytest.raises(TypeError, match="mapping_table"):
        ImageMapperModule("not_a_table")

    with pytest.raises(ValueError, match="Invalid mode"):
        ImageMapperModule(np.eye(4), 2, mode="bogus")

    with pytest.raises(ValueError, match="Invalid target_device"):
        ImageMapperModule(np.eye(4), 2, target_device="tpu")

    from scipy.sparse import csr_matrix

    with pytest.raises(ValueError, match="non-square"):
        ImageMapperModule(csr_matrix((10, 12)))

    with pytest.raises(ValueError, match="output pixels"):
        ImageMapperModule(csr_matrix((10, 16)), image_shape=(3, 3))


@pytest.mark.parametrize("mode", ["auto", "gather", "dense", "compressed_dense"])
@pytest.mark.parametrize("channels_first", [True, False])
def test_image_mapper_module_modes_and_layouts(lst1_geometry, mode, channels_first):
    """All ImageMapperModule modes and channel layouts match BilinearMapper.map_image."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    mod = ImageMapperModule.from_mapper(
        mapper, n_channels=2, channels_first=channels_first, mode=mode
    ).eval()

    rng = np.random.default_rng(42)
    raw_bpc = rng.standard_normal((3, mapper.n_pixels, 2)).astype(np.float32)
    ref_bhwc = mapper.map_image(raw_bpc)
    expected = ref_bhwc.transpose(0, 3, 1, 2) if channels_first else ref_bhwc

    inp = raw_bpc.transpose(0, 2, 1) if channels_first else raw_bpc
    with torch.no_grad():
        got = mod(torch.from_numpy(np.ascontiguousarray(inp))).numpy()

    assert got.shape == expected.shape
    assert float(np.max(np.abs(got - expected))) < 1e-5


def test_image_mapper_auto_resolution_stats_and_geometry_preservation():
    """Auto mode selects compact gather for CPU/portable and GEMM for GPU targets."""
    subarray = get_lst1_subarray_description()
    geom = subarray.tel[1].camera.geometry
    orig_pix_x = geom.pix_x.copy()

    cpu_mod = ImageMapperModule.from_camera_geometry(
        geom, mapper_type="BilinearMapper", subarray=subarray, mode="auto"
    )
    gpu_mod = ImageMapperModule.from_camera_geometry(
        geom,
        mapper_type="BilinearMapper",
        subarray=subarray,
        mode="auto",
        target_device="tensorrt",
    )
    comp_mod = ImageMapperModule.from_camera_geometry(
        geom, mapper_type="BilinearMapper", subarray=subarray, mode="compressed_dense"
    )

    np.testing.assert_allclose(geom.pix_x.to_value("m"), orig_pix_x.to_value("m"))
    assert cpu_mod.resolved_mode == "gather"
    assert gpu_mod.resolved_mode == "dense"
    assert comp_mod.resolved_mode == "compressed_dense"
    assert (
        cpu_mod.stats()["weight_bytes_fp32"]
        < comp_mod.stats()["weight_bytes_fp32"]
        < gpu_mod.stats()["weight_bytes_fp32"]
    )

    for mode in ("gather", "dense", "compressed_dense"):
        empty_mod = ImageMapperModule(
            np.zeros((5, 4), dtype=np.float32), 2, mode=mode
        ).eval()
        with torch.no_grad():
            out = empty_mod(torch.ones(2, 2, 5)).numpy()
        assert out.shape == (2, 2, 2, 2)
        assert np.all(out == 0.0)


@requires_onnx
@pytest.mark.parametrize("embed_mapper", [False, True])
@pytest.mark.parametrize("include_features", [False, True])
def test_export_pytorch_single_and_multi_task_metadata_and_parity(
    tmp_path, lst1_geometry, embed_mapper, include_features
):
    """Export single and combined 3-task PyTorch models to ONNX with metadata and parity."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    ckpts = {}
    models = {}
    for task in ("type", "energy", "cameradirection"):
        ckpt_path, model = _save_tiny_checkpoint(tmp_path / f"{task}.pth", task=task)
        ckpts[task] = ckpt_path
        models[task] = model

    single_onnx = export_pytorch_to_onnx(
        ckpts["energy"],
        tmp_path / "energy.onnx",
        image_mapper=mapper,
        embed_mapper=embed_mapper,
        include_features=include_features,
    )
    single_meta = read_onnx_metadata(single_onnx)
    assert single_meta["task_names"] == ["energy"]
    assert single_meta["embedded_mapper"] is embed_mapper
    assert single_meta["include_features"] is include_features
    assert single_meta["n_channels"] == 2
    assert single_meta["image_shape"] == [110, 110]
    assert single_meta["conv_backend"] == "square"
    assert single_meta["n_pixels"] == (1855 if embed_mapper else None)
    assert single_meta["ctlearn_version"]

    multi_onnx = export_multi_task_to_onnx(
        ckpts,
        tmp_path / "combined.onnx",
        image_mapper=mapper,
        embed_mapper=embed_mapper,
        include_features=include_features,
    )
    multi_meta = read_onnx_metadata(multi_onnx)
    assert multi_meta["task_names"] == ["type", "energy", "cameradirection"]
    assert multi_meta["embedded_mapper"] is embed_mapper
    assert multi_meta["include_features"] is include_features

    # Ensure shared embedded mapper runs only once in the combined ONNX graph
    if embed_mapper:
        import onnx

        proto = onnx.load(str(multi_onnx))
        gather_nodes = [
            node
            for node in proto.graph.node
            if node.op_type == "Gather" and node.input[0] == "raw_image"
        ]
        assert len(gather_nodes) == 1

    engine = ONNXInferenceEngine(multi_onnx, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(3, lst1_geometry.n_pixels, 2)).astype(np.float32)
    mapped = mapper.map_image(raw).transpose(0, 3, 1, 2)

    eng_in = raw.transpose(0, 2, 1) if embed_mapper else mapped
    fvs, preds = engine.predict(eng_in)
    assert isinstance(preds, dict)
    assert list(preds.keys()) == ["type", "energy", "cameradirection"]
    if include_features:
        assert isinstance(fvs, dict)
        assert set(fvs.keys()) == {"type", "energy", "cameradirection"}
    else:
        assert fvs is None

    with torch.no_grad():
        mapped_t = torch.from_numpy(mapped)
        for task in ("type", "energy", "cameradirection"):
            pt_out, pt_feat = models[task](mapped_t)
            pt_arr = (
                pt_out[task].numpy() if isinstance(pt_out, dict) else pt_out.numpy()
            )
            np.testing.assert_allclose(preds[task], pt_arr, rtol=1e-3, atol=1e-4)
            if include_features:
                np.testing.assert_allclose(
                    fvs[task], pt_feat.numpy(), rtol=1e-3, atol=1e-4
                )


@requires_onnx
def test_export_resnet_and_conv_backend_validation(tmp_path, lst1_geometry):
    """Verify ResNet export parity and conv_backend mismatch guard."""
    resnet = PyTorchResNet(
        input_shape=(2, 110, 110),
        tasks=["energy"],
        architecture=[{"filters": 8, "blocks": 1}, {"filters": 16, "blocks": 1}],
        head_layers={"energy": [16, 1]},
        head_activation_function={"energy": "relu"},
        residual_block_type="basic",
        attention_mechanism="Dual-SE",
        attention_reduction_ratio=4,
    ).model.eval()
    ckpt = tmp_path / "resnet.pth"
    torch.save({"model": resnet, "ctlearn_config": {}}, ckpt)

    bilinear = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    hex_mapper = ImageMapper.from_name("HexagdlyMapper", geometry=lst1_geometry)

    out_onnx = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "resnet_embed.onnx",
        image_mapper=bilinear,
        embed_mapper=True,
    )
    assert read_onnx_metadata(out_onnx)["embedded_mapper"] is True

    with pytest.raises(ValueError, match="Mismatch between image_mapper_type"):
        export_pytorch_to_onnx(
            ckpt,
            tmp_path / "bad.onnx",
            image_mapper=hex_mapper,
            embed_mapper=True,
        )


def test_export_state_dict_rejected_and_keras_importerror(tmp_path, monkeypatch):
    """State-dict-only files and missing tf2onnx raise clear actionable errors."""
    model = _make_tiny_pytorch_model("energy")
    sd_path = tmp_path / "state_dict.pth"
    torch.save(model.state_dict(), sd_path)

    with pytest.raises(TypeError, match="state_dict"):
        export_pytorch_to_onnx(sd_path, tmp_path / "fail.onnx")

    # Simulate missing tf2onnx even if installed
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tf2onnx":
            raise ImportError("No module named 'tf2onnx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="tf2onnx"):
        export_keras_to_onnx(tmp_path / "dummy.keras", tmp_path / "keras.onnx")


def test_multi_task_wrapper_shares_same_model_once():
    """MultiTaskCTLearnWrapper avoids duplicating backbone calls for multi-head models."""
    wrapper = PyTorchSingleCNN(
        input_shape=(2, 110, 110),
        tasks=["type", "energy"],
        architecture=[{"filters": 4, "kernel_size": 3, "number": 1}],
        head_layers={"type": [8, 2], "energy": [8, 1]},
        head_activation_function={"type": "relu", "energy": "relu"},
        attention_mechanism=None,
    ).model.eval()

    mt = MultiTaskCTLearnWrapper(
        {"type": wrapper, "energy": wrapper}, include_features=True
    )
    x = torch.randn(2, 2, 110, 110)
    out = mt(x)
    assert isinstance(out, tuple) and len(out) == 3


@requires_onnx
def test_onnx_engine_provider_auto_negotiation_and_fallback(tmp_path, monkeypatch):
    """ONNXInferenceEngine negotiates available providers and falls back to CPU."""
    import onnxruntime as ort

    ckpt, _ = _save_tiny_checkpoint(tmp_path / "e.pth", "energy")
    onnx_path = export_pytorch_to_onnx(
        ckpt, tmp_path / "e.onnx", input_shape=(2, 110, 110), validate=False
    )

    real_session = ort.InferenceSession
    recorded_providers = []

    def fake_session(model_str, sess_options=None, providers=None):
        recorded_providers.append(list(providers))
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("Simulated CUDA EP init failure")
        return real_session(model_str, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr("ctlearn.inference.engines._is_cuda_available", lambda: True)
    monkeypatch.setattr(ort, "InferenceSession", fake_session)

    engine = ONNXInferenceEngine(onnx_path)
    assert recorded_providers[0] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert recorded_providers[1] == ["CPUExecutionProvider"]
    assert engine.providers == ["CPUExecutionProvider"]


@requires_onnx
def test_trt_cache_key_determinism_and_error_guards(tmp_path, monkeypatch):
    """TRT cache keys are deterministic and change when any hardware/build parameter changes."""
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "e.pth", "energy")
    onnx_a = export_pytorch_to_onnx(
        ckpt, tmp_path / "a.onnx", input_shape=(2, 110, 110), validate=False
    )
    onnx_b = export_pytorch_to_onnx(
        ckpt, tmp_path / "b.onnx", input_shape=(2, 64, 64), validate=False
    )

    base_kwargs = {
        "gpu_name": "NVIDIA L40S",
        "sm_arch": "sm_89",
        "trt_version": "11.5.0.63",
        "precision": "fp16",
        "batch_profile": (1, 256, 1024),
    }
    k1 = compute_trt_cache_key(onnx_a, **base_kwargs)
    k2 = compute_trt_cache_key(onnx_a, **base_kwargs)
    assert k1 == k2

    p1 = get_trt_cache_path(onnx_a, cache_dir=tmp_path / "cache", **base_kwargs)
    p2 = get_trt_cache_path(onnx_a, cache_dir=tmp_path / "cache", **base_kwargs)
    assert p1 == p2

    # Varying each parameter produces a distinct cache key
    assert compute_trt_cache_key(onnx_b, **base_kwargs) != k1
    for field, alt in (
        ("gpu_name", "NVIDIA A100"),
        ("sm_arch", "sm_80"),
        ("trt_version", "10.0.0"),
        ("precision", "fp32"),
        ("batch_profile", (1, 128, 512)),
    ):
        modified = dict(base_kwargs, **{field: alt})
        assert compute_trt_cache_key(onnx_a, **modified) != k1

    # No CUDA GPU -> actionable RuntimeError
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        TensorRTInferenceEngine(onnx_a)

    # Invalid precision / batch profile
    with pytest.raises(ValueError, match="precision"):
        TensorRTInferenceEngine(onnx_a, precision="int4")
    with pytest.raises(ValueError, match="batch profile"):
        TensorRTInferenceEngine(onnx_a, min_batch=16, opt_batch=8, max_batch_size=32)

    # Missing tensorrt -> actionable ImportError
    real_import = builtins.__import__

    def no_trt_import(name, *args, **kwargs):
        if name == "tensorrt":
            raise ImportError("No module named 'tensorrt'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_trt_import)
    with pytest.raises(ImportError, match="tensorrt"):
        TensorRTInferenceEngine(onnx_a)


@requires_onnx
def test_trt_v10_mocked_build_cache_and_execute(tmp_path, monkeypatch, lst1_geometry):
    """Mocked TensorRT v10+ build, deterministic cache hit, and execute_async_v3 path."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")
    onnx_path = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "energy_embed.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        include_features=True,
        validate=False,
    )

    build_calls = []
    v3_calls = []

    class FakeEnumVal:
        def __init__(self, val):
            self.value = val

        def __int__(self):
            return self.value

    class FakeStream:
        cuda_stream = 999
        device = torch.device("cuda", 0)

        def synchronize(self):
            pass

    class FakeEngine:
        num_io_tensors = 3
        _names = ("raw_image", "energy", "features")

        def get_tensor_name(self, idx):
            return self._names[idx]

        def get_tensor_mode(self, name):
            return "INPUT" if name == "raw_image" else "OUTPUT"

        def get_tensor_dtype(self, name):
            return "FLOAT"

        def create_execution_context(self):
            return FakeContext()

    class FakeContext:
        def __init__(self):
            self.shapes = {}
            self.addrs = {}

        def set_input_shape(self, name, shape):
            self.shapes[name] = shape
            batch = shape[0]
            self.shapes["energy"] = (batch, 1)
            self.shapes["features"] = (batch, 16)

        def get_tensor_shape(self, name):
            return self.shapes[name]

        def set_tensor_address(self, name, addr):
            self.addrs[name] = addr

        def execute_async_v3(self, stream_handle):
            v3_calls.append((stream_handle, dict(self.shapes), dict(self.addrs)))
            return True

    class FakeProfile:
        def set_shape(self, name, min_s, opt_s, max_s):
            self.last = (name, min_s, opt_s, max_s)

    class FakeConfig:
        def set_memory_pool_limit(self, pool, size):
            pass

        def set_flag(self, flag):
            pass

        def add_optimization_profile(self, prof):
            pass

    class FakeInput:
        def __init__(self):
            self.name = "raw_image"
            self.shape = (-1, 2, 1855)

    class FakeNetwork:
        num_inputs = 1

        def get_input(self, idx):
            return FakeInput()

    class FakeParser:
        def __init__(self, net, logger):
            self.num_errors = 0

        def parse_from_file(self, path):
            return True

    class FakeBuilder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return FakeNetwork()

        def create_builder_config(self):
            return FakeConfig()

        def create_optimization_profile(self):
            return FakeProfile()

        def build_serialized_network(self, network, config):
            build_calls.append(1)
            return b"FAKE_TRT_PLAN"

    class FakeRuntime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            assert data == b"FAKE_TRT_PLAN"
            return FakeEngine()

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.4.0"
    fake_trt.Logger = types.SimpleNamespace(WARNING=2)
    fake_trt.Logger = type(
        "Logger", (), {"WARNING": 2, "__init__": lambda self, lvl: None}
    )
    fake_trt.Runtime = FakeRuntime
    fake_trt.Builder = FakeBuilder
    fake_trt.OnnxParser = FakeParser
    fake_trt.TensorIOMode = types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT")
    fake_trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(
        EXPLICIT_BATCH=FakeEnumVal(0)
    )
    fake_trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)
    fake_trt.BuilderFlag = types.SimpleNamespace(FP16=1)
    fake_trt.float32 = "FLOAT"
    fake_trt.int32 = "INT32"
    fake_trt.int64 = "INT64"
    fake_trt.bool = "BOOL"
    fake_trt.float16 = "HALF"

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "NVIDIA L40S")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 9))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(
        TensorRTInferenceEngine, "_create_cuda_stream", lambda self: FakeStream()
    )

    cache_dir = tmp_path / "trt_cache"
    eng1 = TensorRTInferenceEngine(
        onnx_path,
        precision="fp16",
        cache_dir=cache_dir,
        min_batch=1,
        opt_batch=8,
        max_batch_size=32,
    )
    # Override tensor allocation device to CPU so execute_async_v3 runs without GPU
    eng1._device = torch.device("cpu")
    assert len(build_calls) == 1
    assert eng1.engine_path.exists()
    assert read_engine_metadata(eng1.engine_path)["embedded_mapper"] is True

    # Second instantiation must hit cache without rebuilding
    eng2 = load_inference_engine(
        onnx_path,
        backend="tensorrt",
        precision="fp16",
        cache_dir=cache_dir,
        min_batch=1,
        opt_batch=8,
        max_batch_size=32,
    )
    assert isinstance(eng2, TensorRTInferenceEngine)
    assert len(build_calls) == 1

    fvs, preds = eng1.predict(np.zeros((4, 2, 1855), dtype=np.float32))
    assert len(v3_calls) == 1
    assert v3_calls[0][0] == 999
    assert preds.shape == (4, 1)
    assert fvs.shape == (4, 16)

    # Prebuilt .engine load uses sidecar metadata directly
    eng3 = load_inference_engine(eng1.engine_path)
    assert isinstance(eng3, TensorRTInferenceEngine)
    assert eng3.embedded_mapper is True


@requires_onnx
def test_trt_v8_mocked_bindings_fallback(tmp_path, monkeypatch, lst1_geometry):
    """TensorRTInferenceEngine falls back cleanly to TRT v8 execute_async_v2 API."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")
    onnx_path = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "energy.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        include_features=False,
        validate=False,
    )
    engine_file = tmp_path / "v8_plan.engine"
    engine_file.write_bytes(b"V8_PLAN")
    engine_file.with_suffix(".engine.meta.json").write_text(
        json.dumps(read_onnx_metadata(onnx_path)), encoding="utf-8"
    )

    v2_calls = []

    class FakeStream:
        cuda_stream = 321
        device = torch.device("cuda", 0)

        def synchronize(self):
            pass

    class FakeV8Context:
        def __init__(self):
            self.shapes = {}

        def set_binding_shape(self, idx, shape):
            self.shapes[idx] = shape
            self.shapes[1] = (shape[0], 1)

        def get_binding_shape(self, idx):
            return self.shapes[idx]

        def execute_async_v2(self, bindings, stream_handle):
            v2_calls.append((list(bindings), stream_handle))
            return True

    class FakeV8Engine:
        num_bindings = 2
        _names = ("raw_image", "energy")

        def binding_is_input(self, idx):
            return idx == 0

        def get_binding_name(self, idx):
            return self._names[idx]

        def get_binding_index(self, name):
            return self._names.index(name)

        def get_binding_dtype(self, idx):
            return "FLOAT"

        def create_execution_context(self):
            return FakeV8Context()

    class FakeRuntime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            return FakeV8Engine()

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "8.6.1"
    fake_trt.Logger = type(
        "Logger", (), {"WARNING": 2, "__init__": lambda self, lvl: None}
    )
    fake_trt.Runtime = FakeRuntime
    fake_trt.float32 = "FLOAT"
    fake_trt.int32 = "INT32"
    fake_trt.int64 = "INT64"
    fake_trt.bool = "BOOL"

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(
        TensorRTInferenceEngine, "_create_cuda_stream", lambda self: FakeStream()
    )

    eng = TensorRTInferenceEngine(engine_file)
    eng._device = torch.device("cpu")
    fvs, preds = eng.predict(np.zeros((2, 2, 1855), dtype=np.float32))
    assert fvs is None
    assert preds.shape == (2, 1)
    assert len(v2_calls) == 1
    assert v2_calls[0][1] == 321


@requires_onnx
def test_lst1_rejects_missing_features_when_dl1_features_enabled(
    tmp_path, mock_lst1_dl1_file
):
    """Requesting --dl1-features with an ONNX exported without features fails clearly."""
    ckpt_e, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")
    onnx_no_feat = export_pytorch_to_onnx(
        ckpt_e,
        tmp_path / "energy_no_feat.onnx",
        input_shape=(2, 110, 110),
        include_features=False,
        validate=False,
    )
    with pytest.raises(ToolConfigurationError, match="without feature outputs"):
        run_tool(
            LST1PredictionTool(),
            argv=[
                f"--input_url={mock_lst1_dl1_file}",
                f"--output={tmp_path / 'out.dl2.h5'}",
                f"--energy_model={onnx_no_feat}",
                "--dl1-features",
                "--overwrite",
            ],
            cwd=tmp_path,
        )


@requires_onnx
def test_export_cli_tool_and_lst1_end_to_end(tmp_path, mock_lst1_dl1_file, monkeypatch):
    """Run ctlearn-export-model CLI and LST1PredictionTool end-to-end with ONNX models."""
    pth_models = {}
    for task in ("type", "energy", "cameradirection"):
        ckpt_path, _ = _save_tiny_checkpoint(tmp_path / f"{task}.pth", task=task)
        pth_models[task] = ckpt_path

    # Export individual mapped ONNX models and one combined embedded-mapper ONNX via CLI
    onnx_mapped = {}
    for task, ckpt_path in pth_models.items():
        out_onnx = tmp_path / f"{task}_mapped.onnx"
        assert (
            run_tool(
                ExportCTLearnModel(),
                argv=[
                    f"--model={ckpt_path}",
                    f"--output={out_onnx}",
                    "--include-features",
                    "--overwrite",
                ],
                cwd=tmp_path,
            )
            == 0
        )
        onnx_mapped[task] = out_onnx

    combined_onnx = tmp_path / "combined_embedded.onnx"
    assert (
        run_tool(
            ExportCTLearnModel(),
            argv=[
                f"--type_model={pth_models['type']}",
                f"--energy_model={pth_models['energy']}",
                f"--cameradirection_model={pth_models['cameradirection']}",
                f"--output={combined_onnx}",
                "--embed-mapper",
                "--include-features",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    # Overwrite=False guard rejects existing file
    with pytest.raises(ToolConfigurationError, match="already exists"):
        run_tool(
            ExportCTLearnModel(),
            argv=[f"--model={pth_models['energy']}", f"--output={combined_onnx}"],
            cwd=tmp_path,
        )

    pth_out = tmp_path / "pth.dl2.h5"
    onnx_mapped_out = tmp_path / "onnx_mapped.dl2.h5"
    onnx_embed_out = tmp_path / "onnx_embed.dl2.h5"

    common_argv = [
        f"--input_url={mock_lst1_dl1_file}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        "--dl1-features",
        "--dl2-telescope",
        "--overwrite",
    ]

    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_argv
            + [
                f"--output={pth_out}",
                f"--type_model={pth_models['type']}",
                f"--energy_model={pth_models['energy']}",
                f"--cameradirection_model={pth_models['cameradirection']}",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_argv
            + [
                f"--output={onnx_mapped_out}",
                f"--type_model={onnx_mapped['type']}",
                f"--energy_model={onnx_mapped['energy']}",
                f"--cameradirection_model={onnx_mapped['cameradirection']}",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    # Spy on ImageMapper.map_image to ensure CPU mapping is skipped when embedded_mapper=True
    map_calls = []
    orig_map = ImageMapper.map_image

    def spy_map(self_mapper, raw_vectors):
        map_calls.append(raw_vectors.shape)
        return orig_map(self_mapper, raw_vectors)

    monkeypatch.setattr(ImageMapper, "map_image", spy_map)
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=common_argv
            + [
                f"--output={onnx_embed_out}",
                f"--type_model={combined_onnx}",
                f"--energy_model={combined_onnx}",
                f"--cameradirection_model={combined_onnx}",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    assert map_calls == []

    # Verify DL2 HDF5 tables and DL1 features match PyTorch baseline
    with (
        TableLoader(pth_out) as l_pth,
        TableLoader(onnx_mapped_out) as l_map,
        TableLoader(onnx_embed_out) as l_emb,
    ):
        sub_pth = l_pth.read_subarray_events(dl2=True)
        sub_map = l_map.read_subarray_events(dl2=True)
        sub_emb = l_emb.read_subarray_events(dl2=True)
        for col in (
            "CTLearnClassifier_prediction",
            "CTLearnRegressor_energy",
            "CTLearnCameraReconstructor_alt",
            "CTLearnCameraReconstructor_az",
        ):
            np.testing.assert_allclose(sub_map[col], sub_pth[col], rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(sub_emb[col], sub_pth[col], rtol=1e-3, atol=1e-4)

    feat_path = f"{DL1_TEL_GROUP}/features/CTLearn/tel_001"
    f_pth = read_table(pth_out, feat_path)
    f_emb = read_table(onnx_embed_out, feat_path)
    for col in (
        "CTLearn_tel_particletype_feature_vectors",
        "CTLearn_tel_energy_feature_vectors",
        "CTLearn_tel_geometry_feature_vectors",
    ):
        np.testing.assert_allclose(f_emb[col], f_pth[col], rtol=1e-3, atol=1e-4)


@requires_onnx
def test_predict_mono_model_with_embedded_onnx(
    tmp_path, dl1_gamma_tel2_file, monkeypatch
):
    """MonoPredictCTLearnModel runs end-to-end with embedded ONNX and skips CPU map_image."""
    sub_geom = (
        SubarrayDescription.from_hdf(
            dl1_gamma_tel2_file, focal_length_choice="EQUIVALENT"
        )
        .tel[2]
        .camera.geometry
    )
    mapper = ImageMapper.from_name("BilinearMapper", geometry=sub_geom)
    ckpt_e, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")
    onnx_e = export_pytorch_to_onnx(
        ckpt_e,
        tmp_path / "energy_embed.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        include_features=True,
    )

    map_calls = []
    orig_map = ImageMapper.map_image

    def spy_map(self_mapper, raw_vectors):
        map_calls.append(raw_vectors.shape)
        return orig_map(self_mapper, raw_vectors)

    monkeypatch.setattr(ImageMapper, "map_image", spy_map)

    out_pth = tmp_path / "mono_pth.dl2.h5"
    out_onnx = tmp_path / "mono_onnx.dl2.h5"
    base_argv = [
        f"--input_url={dl1_gamma_tel2_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--DLImageReader.channels=cleaned_image",
        "--DLImageReader.channels=cleaned_relative_peak_time",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--dl1-features",
        "--no-dl1-images",
        "--no-true-images",
    ]
    assert (
        run_tool(
            MonoPredictCTLearnModel(),
            argv=base_argv + [f"--output={out_pth}", f"--energy_model={ckpt_e}"],
            cwd=tmp_path,
        )
        == 0
    )
    assert len(map_calls) > 0
    map_calls.clear()

    assert (
        run_tool(
            MonoPredictCTLearnModel(),
            argv=base_argv + [f"--output={out_onnx}", f"--energy_model={onnx_e}"],
            cwd=tmp_path,
        )
        == 0
    )
    assert map_calls == []

    with (
        TableLoader(out_pth, focal_length_choice="EQUIVALENT") as l_pth,
        TableLoader(out_onnx, focal_length_choice="EQUIVALENT") as l_onnx,
    ):
        t_pth = l_pth.read_subarray_events(dl2=True)
        t_onnx = l_onnx.read_subarray_events(dl2=True)
        np.testing.assert_allclose(
            t_onnx["CTLearnRegressor_energy"],
            t_pth["CTLearnRegressor_energy"],
            rtol=1e-3,
            atol=1e-4,
        )


@requires_onnx
@pytest.mark.skipif(
    REAL_ENERGY_CKPT is None
    or REAL_RUN02992_DL1 is None
    or not REAL_ENERGY_CKPT.exists()
    or not REAL_RUN02992_DL1.exists(),
    reason="Real ThinResNet checkpoint or Run02992 DL1 file not available on host",
)
def test_real_checkpoint_export_and_run02992_parity(tmp_path, lst1_geometry):
    """Export real ThinResNet checkpoint (mapped & embedded) and verify Run02992 parity."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)

    mapped_onnx = export_pytorch_to_onnx(
        REAL_ENERGY_CKPT,
        tmp_path / "real_mapped.onnx",
        image_mapper=mapper,
        embed_mapper=False,
        include_features=True,
    )
    embed_onnx = export_pytorch_to_onnx(
        REAL_ENERGY_CKPT,
        tmp_path / "real_embed.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        include_features=True,
    )

    # Embedded sparse gather adds ~428 KB, not ~90 MB
    assert embed_onnx.stat().st_size - mapped_onnx.stat().st_size < 1_000_000

    img_tbl = read_table(
        REAL_RUN02992_DL1, "/dl1/event/telescope/image/LST_LSTCam", start=0, stop=200
    )
    par_tbl = read_table(
        REAL_RUN02992_DL1,
        "/dl1/event/telescope/parameters/LST_LSTCam",
        start=0,
        stop=200,
    )
    joined = join(img_tbl, par_tbl, keys=["event_id"])
    valid = joined[(joined["event_type"] == 32) & (joined["intensity"] > 50.0)][:16]

    with tables.open_file(REAL_RUN02992_DL1) as h5f:
        attrs = h5f.get_node("/dl1/event/telescope/image/LST_LSTCam")._v_attrs
        transforms = {
            "image_scale": getattr(attrs, "CTAFIELD_3_TRANSFORM_SCALE", 0.0),
            "image_offset": getattr(attrs, "CTAFIELD_3_TRANSFORM_OFFSET", 0),
            "peak_time_scale": getattr(attrs, "CTAFIELD_4_TRANSFORM_SCALE", 0.0),
            "peak_time_offset": getattr(attrs, "CTAFIELD_4_TRANSFORM_OFFSET", 0),
        }

    channels = ["cleaned_image", "cleaned_relative_peak_time"]
    raw_evs = np.stack(
        [get_unmapped_image(row, channels, transforms) for row in valid], axis=0
    ).astype(np.float32)
    mapped_evs = mapper.map_image(raw_evs).astype(np.float32)

    pt_model = torch.load(REAL_ENERGY_CKPT, map_location="cpu", weights_only=False)[
        "model"
    ].eval()
    with torch.no_grad():
        pt_out, pt_feat = pt_model(torch.from_numpy(mapped_evs.transpose(0, 3, 1, 2)))
        pt_energy = pt_out["energy"].numpy()
        pt_features = pt_feat.numpy()

    eng_mapped = ONNXInferenceEngine(mapped_onnx, providers=["CPUExecutionProvider"])
    eng_embed = ONNXInferenceEngine(embed_onnx, providers=["CPUExecutionProvider"])

    f_m, p_m = eng_mapped.predict(mapped_evs.transpose(0, 3, 1, 2))
    f_e, p_e = eng_embed.predict(raw_evs.transpose(0, 2, 1))

    np.testing.assert_allclose(p_m, pt_energy, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(p_e, pt_energy, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(f_m, pt_features, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(f_e, pt_features, rtol=1e-3, atol=1e-4)


@requires_onnx
def test_export_embed_false_does_not_embed_even_when_mapper_passed_and_fp16(
    tmp_path, lst1_geometry
):
    """Passing image_mapper with embed_mapper=False must keep 4D mapped input, and FP16 halves weights."""
    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")

    mapped_onnx = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "mapped.onnx",
        image_mapper=mapper,
        embed_mapper=False,
        include_features=True,
    )
    meta_mapped = read_onnx_metadata(mapped_onnx)
    assert meta_mapped["embedded_mapper"] is False
    assert meta_mapped["mapper_mode"] == "none"
    assert meta_mapped["input_shape"] == ["batch_size", 2, 110, 110]

    dense_fp32 = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "dense_fp32.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        mapper_mode="dense",
        fp16=False,
    )
    dense_fp16 = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "dense_fp16.onnx",
        image_mapper=mapper,
        embed_mapper=True,
        mapper_mode="dense",
        fp16=True,
    )
    assert dense_fp16.stat().st_size < dense_fp32.stat().st_size * 0.6
    assert read_onnx_metadata(dense_fp16)["precision"] == "fp16"

    gather_fp16 = tmp_path / "gather_fp16.onnx"
    gather_fp32 = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "gather_fp32.onnx",
        embed_mapper=True,
        mapper_mode="auto",
    )
    assert read_onnx_metadata(gather_fp32)["mapper_mode"] == "gather"
    convert_onnx_to_fp16(gather_fp32, output_path=gather_fp16)
    eng = ONNXInferenceEngine(gather_fp16, providers=["CPUExecutionProvider"])
    _, out = eng.predict(np.zeros((2, 2, 1855), dtype=np.float32))
    assert out.shape == (2, 1)


@requires_onnx
def test_export_cli_mapper_modes_and_trt11_builder_without_fp16_flag(
    tmp_path, monkeypatch
):
    """CLI exposes --mapper-mode auto|gather|dense|compressed_dense and TRT11 builder handles missing FP16 flag."""
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")

    for mode, expected_resolved in (
        ("auto", "gather"),
        ("gather", "gather"),
        ("compressed_dense", "compressed_dense"),
        ("dense", "dense"),
    ):
        out_onnx = tmp_path / f"cli_{mode}.onnx"
        assert (
            run_tool(
                ExportCTLearnModel(),
                argv=[
                    f"--model={ckpt}",
                    f"--output={out_onnx}",
                    "--embed-mapper",
                    f"--mapper-mode={mode}",
                    "--overwrite",
                ],
                cwd=tmp_path,
            )
            == 0
        )
        meta = read_onnx_metadata(out_onnx)
        assert meta["embedded_mapper"] is True
        assert meta["mapper_mode"] == expected_resolved

    # Simulate TensorRT 11 strongly-typed environment where BuilderFlag.FP16 & EXPLICIT_BATCH are absent
    built = []

    class FakeProfile:
        def set_shape(self, name, min_s, opt_s, max_s):
            self.last = (name, min_s, opt_s, max_s)

    class FakeConfig:
        def set_memory_pool_limit(self, pool, size):
            pass

        def add_optimization_profile(self, prof):
            self.profile = prof

    class FakeInput:
        name = "raw_image"
        shape = (-1, 2, 1855)

    class FakeNetwork:
        num_inputs = 1

        def get_input(self, idx):
            return FakeInput()

    class FakeParser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            return True

    class FakeBuilder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return FakeNetwork()

        def create_builder_config(self):
            return FakeConfig()

        def create_optimization_profile(self):
            return FakeProfile()

        def build_serialized_network(self, network, config):
            built.append(config.profile.last)
            return b"TRT11_PLAN"

    fake_trt11 = types.SimpleNamespace(
        __version__="11.5.0.63",
        Logger=type("Logger", (), {"WARNING": 2, "__init__": lambda self, lvl: None}),
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=types.SimpleNamespace(),
        BuilderFlag=types.SimpleNamespace(),
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt11)

    with pytest.warns(RuntimeWarning, match="BuilderFlag.FP16"):
        plan_path = build_trt_engine_from_onnx(
            tmp_path / "cli_auto.onnx",
            precision="fp16",
            cache_dir=tmp_path / "trt11_cache",
            gpu_name="NVIDIA L40S",
            sm_arch="sm_89",
        )
    assert plan_path.exists()
    assert len(built) == 1
    assert built[0] == ("raw_image", (1, 2, 1855), (256, 2, 1855), (1024, 2, 1855))


@requires_onnx
def test_export_metadata_handles_sets_paths_enums_and_reader_validation(tmp_path):
    """Exported ctlearn_config serializes sets/Paths/Enums cleanly and validates reader config."""
    from ctapipe.instrument.optics import FocalLengthKind

    from ctlearn.tools.utils import validate_saved_reader_config

    model = _make_tiny_pytorch_model("energy")
    ckpt_path = tmp_path / "cfg_model.pth"
    torch.save(
        {
            "model": model,
            "ctlearn_config": {
                "TrainCTLearnPyTorchModel": {"reco_tasks": ["energy"]},
                "DLImageReader": {
                    "channels": ["cleaned_image", "cleaned_relative_peak_time"],
                    "focal_length_choice": FocalLengthKind.EQUIVALENT,
                },
                "DLDataReader": {
                    "allowed_tels": {1, 2},
                    "output_dir": tmp_path / "out",
                },
            },
        },
        ckpt_path,
    )
    onnx_path = export_pytorch_to_onnx(
        ckpt_path, tmp_path / "cfg_model.onnx", embed_mapper=True, validate=False
    )
    meta = read_onnx_metadata(onnx_path)
    saved_cfg = meta["ctlearn_config"]
    assert saved_cfg["DLDataReader"]["allowed_tels"] == [1, 2]
    validate_saved_reader_config(
        saved_cfg,
        {"DLDataReader": {"allowed_tels": {1, 2}, "output_dir": tmp_path / "out"}},
    )
    with pytest.raises(ValueError, match="Configuration mismatch"):
        validate_saved_reader_config(saved_cfg, {"DLDataReader": {"allowed_tels": {1}}})


def _install_fake_trt_builder(monkeypatch):
    """Install a lightweight fake TensorRT builder and CUDA identity in sys.modules."""

    class FakeProfile:
        def set_shape(self, name, min_s, opt_s, max_s):
            self.last = (name, min_s, opt_s, max_s)

    class FakeConfig:
        def set_memory_pool_limit(self, pool, size):
            pass

        def set_flag(self, flag):
            pass

        def add_optimization_profile(self, prof):
            self.profile = prof

    class FakeInput:
        name = "input"
        shape = (-1, 2, 64, 64)

    class FakeNetwork:
        num_inputs = 1

        def get_input(self, idx):
            return FakeInput()

    class FakeParser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            return True

    class FakeBuilder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return FakeNetwork()

        def create_builder_config(self):
            return FakeConfig()

        def create_optimization_profile(self):
            return FakeProfile()

        def build_serialized_network(self, network, config):
            return b"FAKE_TRT_ENGINE_BYTES"

    fake_trt = types.SimpleNamespace(
        __version__="10.4.0",
        Logger=type("Logger", (), {"WARNING": 2, "__init__": lambda self, lvl: None}),
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=types.SimpleNamespace(EXPLICIT_BATCH=0),
        BuilderFlag=types.SimpleNamespace(FP16=1),
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr("ctlearn.inference.engines._is_cuda_available", lambda: True)
    monkeypatch.setattr(
        "ctlearn.inference.engines._query_cuda_identity",
        lambda device_id: ("NVIDIA L40S", "sm_89"),
    )


def _write_test_subarray_file(path: Path, tel_id: int = 2) -> Path:
    """Write a minimal SubarrayDescription HDF5 file for CLI subarray tests."""
    lst1 = get_lst1_subarray_description()
    sub = SubarrayDescription(
        f"TestSubarrayTel{tel_id}",
        tel_positions={tel_id: lst1.positions[1]},
        tel_descriptions={tel_id: lst1.tel[1]},
        reference_location=lst1.reference_location,
    )
    sub.to_hdf(path, overwrite=True)
    return path


@requires_onnx
def test_export_cli_aliases_and_tool_overwrite_inheritance(tmp_path):
    """ExportCTLearnModel inherits Tool.overwrite and supports all dashed/underscore CLI aliases."""
    assert "overwrite" not in ExportCTLearnModel.__dict__
    assert ExportCTLearnModel.overwrite is Tool.overwrite

    sub_path = _write_test_subarray_file(tmp_path / "subarray_tel2.h5", tel_id=2)
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")

    # Verify --overwrite / --no-overwrite toggle inherited Tool.overwrite cleanly
    t_yes = ExportCTLearnModel()
    t_yes.initialize(["--overwrite"])
    assert t_yes.overwrite is True
    assert t_yes.trait_warning_handler.errors == []

    t_no = ExportCTLearnModel()
    t_no.initialize(["--overwrite", "--no-overwrite"])
    assert t_no.overwrite is False
    assert t_no.trait_warning_handler.errors == []

    # Verify underscore alias parsing with zero unrecognized-alias warnings
    t_under = ExportCTLearnModel()
    t_under.initialize(
        [
            f"--model={ckpt}",
            f"--subarray_file={sub_path}",
            "--tel_id=2",
            "--focal_length_choice=EQUIVALENT",
            "--input_shape=2",
            "--input_shape=64",
            "--input_shape=64",
            "--opset_version=18",
            "--rtol=1e-2",
            "--atol=1e-3",
        ]
    )
    assert t_under.trait_warning_handler.errors == []
    assert t_under.subarray_file == sub_path
    assert t_under.tel_id == 2
    assert t_under.focal_length_choice == FocalLengthKind.EQUIVALENT
    assert t_under.input_shape == [2, 64, 64]
    assert t_under.opset_version == 18
    assert t_under.rtol == pytest.approx(1e-2)
    assert t_under.atol == pytest.approx(1e-3)

    # End-to-end CLI export using dashed aliases (--input-shape, --opset-version, --rtol, --atol)
    out_shaped = tmp_path / "shaped.onnx"
    tool_shaped = ExportCTLearnModel()
    assert (
        run_tool(
            tool_shaped,
            argv=[
                f"--model={ckpt}",
                f"--output={out_shaped}",
                "--input-shape=2",
                "--input-shape=64",
                "--input-shape=64",
                "--opset-version=18",
                "--rtol=1e-2",
                "--atol=1e-3",
                "--no-overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    assert tool_shaped.trait_warning_handler.errors == []
    shaped_meta = read_onnx_metadata(out_shaped)
    assert shaped_meta["input_shape"] == ["batch_size", 2, 64, 64]
    import onnx

    assert onnx.load(str(out_shaped)).opset_import[0].version == 18

    # End-to-end CLI export using --subarray-file, --tel-id, and --focal-length-choice
    out_sub = tmp_path / "sub_embed.onnx"
    tool_sub = ExportCTLearnModel()
    assert (
        run_tool(
            tool_sub,
            argv=[
                f"--model={ckpt}",
                f"--output={out_sub}",
                f"--subarray-file={sub_path}",
                "--tel-id=2",
                "--focal-length-choice=EQUIVALENT",
                "--embed-mapper",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    assert tool_sub.trait_warning_handler.errors == []
    assert read_onnx_metadata(out_sub)["embedded_mapper"] is True


@requires_onnx
def test_export_cli_intermediate_onnx_overwrite_guard(tmp_path, monkeypatch):
    """Exporting to .engine/.trt rejects existing intermediate .onnx when overwrite=False."""
    ckpt, _ = _save_tiny_checkpoint(tmp_path / "energy.pth", "energy")

    for suffix in (".engine", ".trt"):
        stem = f"model_{suffix[1:]}"
        intermediate_onnx = tmp_path / f"{stem}.onnx"
        intermediate_onnx.write_bytes(b"KEEP_EXISTING_ONNX")
        out_trt = tmp_path / f"{stem}{suffix}"

        with pytest.raises(ToolConfigurationError, match="already exists"):
            run_tool(
                ExportCTLearnModel(),
                argv=[
                    f"--model={ckpt}",
                    f"--output={out_trt}",
                    "--input-shape=2",
                    "--input-shape=64",
                    "--input-shape=64",
                ],
                cwd=tmp_path,
            )
        assert intermediate_onnx.read_bytes() == b"KEEP_EXISTING_ONNX"
        assert not out_trt.exists()

    # With --overwrite, intermediate .onnx is replaced and .engine is built
    _install_fake_trt_builder(monkeypatch)
    out_engine = tmp_path / "model_engine.engine"
    assert (
        run_tool(
            ExportCTLearnModel(),
            argv=[
                f"--model={ckpt}",
                f"--output={out_engine}",
                "--input-shape=2",
                "--input-shape=64",
                "--input-shape=64",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    assert out_engine.exists()
    assert read_onnx_metadata(tmp_path / "model_engine.onnx")["task_names"] == [
        "energy"
    ]


@requires_onnx
def test_export_cli_provenance_registration(tmp_path, monkeypatch):
    """ExportCTLearnModel registers model, task_models, subarray_file, and ONNX/TRT outputs in Provenance."""
    sub_path = _write_test_subarray_file(tmp_path / "subarray_tel2.h5", tel_id=2)
    single_ckpt, _ = _save_tiny_checkpoint(tmp_path / "single_energy.pth", "energy")
    single_out = tmp_path / "single.onnx"
    single_prov = tmp_path / "single.provenance.log"

    Provenance().clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", MissingReferenceMetadata)
        assert (
            run_tool(
                ExportCTLearnModel(),
                argv=[
                    f"--model={single_ckpt}",
                    f"--subarray-file={sub_path}",
                    "--tel-id=2",
                    "--embed-mapper",
                    f"--output={single_out}",
                    f"--provenance-log={single_prov}",
                    "--overwrite",
                ],
                cwd=tmp_path,
            )
            == 0
        )
    assert [w for w in caught if issubclass(w.category, MissingReferenceMetadata)] == []

    prov_single = json.loads(single_prov.read_text(encoding="utf-8"))
    assert len(prov_single) == 1
    assert {(entry["url"], entry["role"]) for entry in prov_single[0]["input"]} >= {
        (str(single_ckpt.resolve()), "Model"),
        (str(sub_path.resolve()), "SubarrayDescription"),
    }
    assert {(entry["url"], entry["role"]) for entry in prov_single[0]["output"]} == {
        (str(single_out.resolve()), "Model")
    }

    # Multi-task export + TensorRT engine output registers all task models and both outputs
    _install_fake_trt_builder(monkeypatch)
    task_ckpts = {
        task: _save_tiny_checkpoint(tmp_path / f"multi_{task}.pth", task=task)[0]
        for task in ("type", "energy", "cameradirection")
    }
    multi_engine = tmp_path / "multi_combined.engine"
    multi_onnx = multi_engine.with_suffix(".onnx")
    multi_prov = tmp_path / "multi.provenance.log"

    Provenance().clear()
    assert (
        run_tool(
            ExportCTLearnModel(),
            argv=[
                f"--type_model={task_ckpts['type']}",
                f"--energy_model={task_ckpts['energy']}",
                f"--cameradirection_model={task_ckpts['cameradirection']}",
                f"--subarray-file={sub_path}",
                "--tel-id=2",
                "--embed-mapper",
                f"--output={multi_engine}",
                f"--provenance-log={multi_prov}",
                "--overwrite",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    prov_multi = json.loads(multi_prov.read_text(encoding="utf-8"))
    assert len(prov_multi) == 1
    multi_inputs = {(entry["url"], entry["role"]) for entry in prov_multi[0]["input"]}
    for task_ckpt in task_ckpts.values():
        assert (str(task_ckpt.resolve()), "Model") in multi_inputs
    assert (str(sub_path.resolve()), "SubarrayDescription") in multi_inputs

    multi_outputs = {(entry["url"], entry["role"]) for entry in prov_multi[0]["output"]}
    assert multi_outputs == {
        (str(multi_onnx.resolve()), "Model"),
        (str(multi_engine.resolve()), "Model"),
    }
    Provenance().clear()


@requires_onnx
def test_onnx_engine_slurm_session_defaults_and_skips_ort_trt_provider(
    tmp_path, monkeypatch
):
    """ONNXInferenceEngine sets explicit threads, error-level logs, and skips ORT TRT."""
    import onnxruntime as ort

    ckpt, _ = _save_tiny_checkpoint(tmp_path / "e_ort_defaults.pth", "energy")
    onnx_path = export_pytorch_to_onnx(
        ckpt,
        tmp_path / "e_ort_defaults.onnx",
        input_shape=(2, 110, 110),
        validate=False,
    )

    real_session = ort.InferenceSession
    captured = {}

    def fake_session(model_str, sess_options=None, providers=None):
        captured["providers"] = list(providers)
        captured["intra_op"] = sess_options.intra_op_num_threads
        captured["severity"] = sess_options.log_severity_level
        return real_session(
            model_str, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    monkeypatch.setattr("ctlearn.inference.engines._is_cuda_available", lambda: True)
    monkeypatch.setattr(ort, "InferenceSession", fake_session)

    engine = ONNXInferenceEngine(onnx_path)
    assert captured["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert captured["intra_op"] >= 1
    assert captured["severity"] == 3
    assert engine.providers == ["CPUExecutionProvider"]


def test_missing_onnx_raises_clear_importerror(tmp_path, monkeypatch):
    """Missing optional 'onnx' package raises an actionable ImportError when invoked."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "onnx" or name.startswith("onnx."):
            raise ImportError("No module named 'onnx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "onnx", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"ctlearn\[onnx\]"):
        read_onnx_metadata(tmp_path / "dummy.onnx")


@requires_onnx
def test_export_keras_to_onnx_mocked_tf2onnx(tmp_path, monkeypatch, lst1_geometry):
    """Test Keras ONNX export metadata, embedded gather mapper, and FP16 via mocked tf2onnx."""
    import keras
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    backbone_in = keras.Input(shape=(110, 110, 2), name="backbone_in")
    bb = keras.layers.GlobalAveragePooling2D()(backbone_in)
    bb = keras.layers.Dense(
        16,
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(0.5),
    )(bb)
    backbone = keras.Model(inputs=backbone_in, outputs=bb, name="backbone")

    img_in = keras.Input(shape=(110, 110, 2), name="image")
    feats = backbone(img_in)
    energy_out = keras.layers.Dense(
        1,
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(1.0),
        name="energy",
    )(feats)
    keras_model = keras.Model(inputs=img_in, outputs=energy_out)
    keras_path = tmp_path / "tiny_keras.keras"
    keras_model.save(keras_path)

    def _fake_from_keras(export_model, input_signature=None, opset=17):
        spec = input_signature[0]
        in_name = spec.name
        in_dims = ["batch_size" if d is None else int(d) for d in spec.shape]
        include_feats = len(export_model.outputs) > 1

        idx0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0")
        c16 = numpy_helper.from_array(np.array([16], dtype=np.int64), name="c16")
        weights = numpy_helper.from_array(
            np.zeros((16, 1), dtype=np.float32), name="w_zero"
        )
        bias = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="b_one")
        fill_val = numpy_helper.from_array(np.array([0.5], dtype=np.float32), name="v")

        nodes = [
            helper.make_node("Shape", [in_name], ["in_shape"]),
            helper.make_node("Gather", ["in_shape", "idx0"], ["b_dim"], axis=0),
            helper.make_node("Concat", ["b_dim", "c16"], ["feat_shape"], axis=0),
            helper.make_node(
                "ConstantOfShape", ["feat_shape"], ["features"], value=fill_val
            ),
            helper.make_node("MatMul", ["features", "w_zero"], ["mm"]),
            helper.make_node("Add", ["mm", "b_one"], ["energy"]),
        ]
        outputs = [
            helper.make_tensor_value_info(
                "energy", TensorProto.FLOAT, ["batch_size", 1]
            )
        ]
        if include_feats:
            outputs.append(
                helper.make_tensor_value_info(
                    "features", TensorProto.FLOAT, ["batch_size", 16]
                )
            )
        graph = helper.make_graph(
            nodes,
            "fake_keras_onnx",
            [helper.make_tensor_value_info(in_name, TensorProto.FLOAT, in_dims)],
            outputs,
            initializer=[idx0, c16, weights, bias],
        )
        model_proto = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", int(opset))],
            ir_version=8,
        )
        onnx.checker.check_model(model_proto)
        return model_proto, {}

    fake_tf2onnx = types.SimpleNamespace(
        convert=types.SimpleNamespace(from_keras=_fake_from_keras)
    )
    monkeypatch.setitem(sys.modules, "tf2onnx", fake_tf2onnx)

    mapper = ImageMapper.from_name("BilinearMapper", geometry=lst1_geometry)

    mapped_path = tmp_path / "keras_mapped.onnx"
    export_keras_to_onnx(
        keras_path,
        mapped_path,
        image_mapper=mapper,
        embed_mapper=False,
        include_features=False,
        fp16=False,
        validate=True,
    )
    meta_mapped = read_onnx_metadata(mapped_path)
    assert meta_mapped["source_framework"] == "keras"
    assert meta_mapped["embedded_mapper"] is False
    assert meta_mapped["image_shape"] == [110, 110]
    assert meta_mapped["n_channels"] == 2
    assert meta_mapped["precision"] == "fp32"
    assert meta_mapped["type_output_is_logits"] is False

    embed_fp16_path = tmp_path / "keras_embed_fp16.onnx"
    export_keras_to_onnx(
        keras_path,
        embed_fp16_path,
        image_mapper=mapper,
        embed_mapper=True,
        include_features=True,
        fp16=True,
        validate=True,
    )
    meta_embed = read_onnx_metadata(embed_fp16_path)
    assert meta_embed["source_framework"] == "keras"
    assert meta_embed["embedded_mapper"] is True
    assert meta_embed["mapper_mode"] == "gather"
    assert meta_embed["include_features"] is True
    assert meta_embed["precision"] == "fp16"
    assert meta_embed["n_pixels"] == lst1_geometry.n_pixels
