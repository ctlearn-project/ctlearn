import importlib
import runpy

import pytest
from ctapipe.core import Tool

import ctlearn.tools as tools


@pytest.mark.parametrize(
    ("module_name", "tool_name"),
    [
        ("ctlearn.tools.predict_mono_model", "MonoPredictCTLearnModel"),
        ("ctlearn.tools.predict_stereo_model", "StereoPredictCTLearnModel"),
        ("ctlearn.tools.predict_LST1", "LST1PredictionTool"),
        ("ctlearn.tools.keras.train_model", "TrainCTLearnKerasModel"),
        ("ctlearn.tools.pytorch.train_model", "TrainCTLearnPyTorchModel"),
    ],
)
def test_module_main_guard_runs_tool(monkeypatch, module_name, tool_name):
    calls = []

    def record_run(tool, *args, **kwargs):
        calls.append(tool)

    monkeypatch.setattr(Tool, "run", record_run)
    runpy.run_module(module_name, run_name="__main__")

    assert len(calls) == 1
    assert type(calls[0]).__name__ == tool_name


@pytest.mark.parametrize(
    ("name", "module_name"),
    [
        ("TrainCTLearnModel", "ctlearn.tools.train_model"),
        ("TrainCTLearnKerasModel", "ctlearn.tools.keras.train_model"),
        ("TrainCTLearnPyTorchModel", "ctlearn.tools.pytorch.train_model"),
        ("LoggingModelCheckpoint", "ctlearn.tools.keras.train_model"),
        ("LST1PredictionTool", "ctlearn.tools.predict_LST1"),
        ("MonoPredictCTLearnModel", "ctlearn.tools.predict_mono_model"),
        ("StereoPredictCTLearnModel", "ctlearn.tools.predict_stereo_model"),
    ],
)
def test_lazy_tool_exports(name, module_name):
    implementation = importlib.import_module(module_name)

    assert getattr(tools, name) is getattr(implementation, name)


def test_unknown_tool_export_raises_attribute_error():
    with pytest.raises(AttributeError, match="unknown_tool"):
        tools.unknown_tool


def test_create_feature_vectors_table_subset_intersects_validity_and_drops_aux():
    from types import SimpleNamespace

    import numpy as np
    from astropy.table import Table

    from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel

    tool = MonoPredictCTLearnModel()
    tool.dl1dh_reader = SimpleNamespace(mode="mono", tel_ids=[1])

    example_identifiers = Table(
        {
            "obs_id": [1, 1, 1],
            "event_id": [10, 11, 12],
            "tel_id": [1, 1, 1],
            "pointing_azimuth": [0.1, 0.2, 0.3],
            "pointing_altitude": [1.0, 1.1, 1.2],
            "time": [100.0, 101.0, 102.0],
        }
    )
    nonexample_identifiers = Table(
        {
            "obs_id": [1],
            "event_id": [13],
            "tel_id": [1],
        }
    )
    particletype_fvs = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
    energy_fvs = np.array([[0.5, 0.6], [0.7, 0.8], [np.nan, 0.9]])

    table = tool._create_feature_vectors_table(
        example_identifiers,
        nonexample_identifiers=nonexample_identifiers,
        particletype_feature_vectors=particletype_fvs,
        energy_feature_vectors=energy_fvs,
        direction_feature_vectors=None,
    )

    for aux_col in ("pointing_azimuth", "pointing_altitude", "time"):
        assert aux_col not in table.colnames
    assert "CTLearn_tel_geometry_feature_vectors" not in table.colnames
    assert "CTLearn_tel_particletype_feature_vectors" in table.colnames
    assert "CTLearn_tel_energy_feature_vectors" in table.colnames
    assert list(table["CTLearn_tel_is_valid"]) == [True, False, False, False]
    assert np.all(np.isnan(table["CTLearn_tel_particletype_feature_vectors"][-1]))
    assert np.all(np.isnan(table["CTLearn_tel_energy_feature_vectors"][-1]))


def test_create_feature_vectors_table_handles_no_feature_vectors():
    from types import SimpleNamespace

    from astropy.table import Table

    from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel

    tool = MonoPredictCTLearnModel()
    tool.dl1dh_reader = SimpleNamespace(mode="mono", tel_ids=[1])

    example_identifiers = Table(
        {
            "obs_id": [1, 1],
            "event_id": [10, 11],
            "tel_id": [1, 1],
            "pointing_azimuth": [0.1, 0.2],
            "pointing_altitude": [1.0, 1.1],
            "time": [100.0, 101.0],
        }
    )
    nonexample_identifiers = Table({"obs_id": [1], "event_id": [12], "tel_id": [1]})

    table = tool._create_feature_vectors_table(
        example_identifiers,
        nonexample_identifiers=nonexample_identifiers,
    )

    for aux_col in ("pointing_azimuth", "pointing_altitude", "time"):
        assert aux_col not in table.colnames
    assert list(table["CTLearn_tel_is_valid"]) == [False, False, False]


def _make_dummy_mono_reader():
    import numpy as np
    from astropy.table import Table

    class _DummyMapper:
        pass

    class _DummyReader:
        mode = "mono"
        input_shape = (4, 4, 2)

        def __init__(self):
            self.image_mappers = {"LSTCam": _DummyMapper()}

        def generate_mono_batch(self, indices):
            data = np.ones((len(indices), 4, 4, 2), dtype=np.float32)
            return Table({"features": data})

    return _DummyReader()


@pytest.mark.parametrize(
    ("device_type", "num_devices", "dl1_features", "expect_dp"),
    [
        ("cuda", 2, False, True),
        ("cuda", 2, True, True),
        ("cpu", 2, False, False),
        ("cuda", 1, False, False),
    ],
)
def test_predict_with_pytorch_model_dataparallel_and_head_keys(
    monkeypatch, device_type, num_devices, dl1_features, expect_dp
):
    import torch
    from torch import nn

    from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel

    class DummyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads_dict = {"type": nn.Linear(4, 2)}

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 2, kernel_size=1)
            self.head = DummyHead()

        def forward(self, x):
            batch_size = x.shape[0]
            logits = torch.arange(batch_size * 2, dtype=torch.float32).reshape(
                batch_size, 2
            )
            features = torch.ones((batch_size, 4), dtype=torch.float32)
            return logits, features

    tool = MonoPredictCTLearnModel()
    tool.dl1dh_reader = _make_dummy_mono_reader()
    tool.indices = [0, 1, 2]
    tool.batch_size = 2
    tool.num_devices = num_devices
    tool.device = torch.device(device_type)
    tool.dl1_features = dl1_features

    dummy_model = DummyModel()
    to_calls = []
    dp_calls = []

    def fake_to(self_tensor, device, *args, **kwargs):
        to_calls.append((device, kwargs.get("non_blocking")))
        return self_tensor

    orig_data_parallel = nn.DataParallel

    class RecordingDataParallel(orig_data_parallel):
        def __init__(self_dp, module, *args, **kwargs):
            dp_calls.append(module)
            super().__init__(module, *args, **kwargs)

    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: dummy_model)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(nn, "DataParallel", RecordingDataParallel)

    predict_data, feature_vectors = tool._predict_with_pytorch_model("unused.pth")

    if expect_dp:
        assert dp_calls == [dummy_model]
    else:
        assert dp_calls == []
    assert all(
        device == torch.device(device_type) and non_blocking is True
        for device, non_blocking in to_calls
    )
    assert "type" in predict_data.colnames
    assert len(predict_data) == 3
    if dl1_features:
        assert feature_vectors is not None
        assert feature_vectors.shape == (3, 4)
    else:
        assert feature_vectors is None


def test_predict_with_keras_model_uses_strategy_scope_and_last_batch_only(
    monkeypatch, tmp_path
):
    import keras

    from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel

    scope_events = []

    class RecordingStrategy:
        def scope(self):
            class _Scope:
                def __enter__(self_inner):
                    scope_events.append("enter")
                    return self_inner

                def __exit__(self_inner, exc_type, exc, tb):
                    scope_events.append("exit")
                    return False

            return _Scope()

    inp = keras.Input((4, 4, 2))
    bb = keras.Model(inp, keras.layers.GlobalAveragePooling2D()(inp), name="backbone")
    out = keras.layers.Dense(2, activation="softmax", name="type")(bb(inp))
    model = keras.Model(inp, out)
    model_path = tmp_path / "dummy.keras"
    model.save(model_path)

    orig_load_model = keras.saving.load_model

    def recording_load_model(path, *args, **kwargs):
        assert scope_events[-1] == "enter"
        return orig_load_model(path, *args, **kwargs)

    monkeypatch.setattr(keras.saving, "load_model", recording_load_model)

    tool = MonoPredictCTLearnModel()
    tool.strategy = RecordingStrategy()
    tool.dl1dh_reader = _make_dummy_mono_reader()
    # Simulate batch_size <= n_events < batch_size * num_devices so primary loader has length 0
    tool.indices = [0, 1, 2]
    tool.batch_size = 2
    tool.num_devices = 2
    tool.last_batch_size = 3
    tool.dl1_features = False

    predict_data, feature_vectors = tool._predict_with_keras_model(model_path)

    assert scope_events == ["enter", "exit"]
    assert feature_vectors is None
    assert "type" in predict_data.colnames
    assert len(predict_data) == 3
