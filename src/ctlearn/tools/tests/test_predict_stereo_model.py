import shutil

import numpy as np
import pytest
from ctapipe.core import Provenance, run_tool
from ctapipe.io import TableLoader, read_table
from ctapipe.io.hdf5dataformat import (
    DL1_SUBARRAY_GROUP,
    DL2_SUBARRAY_ENERGY_GROUP,
    DL2_SUBARRAY_GEOMETRY_GROUP,
    DL2_SUBARRAY_PARTICLETYPE_GROUP,
)
from dl1_data_handler.io.reader.base import DLDataReader

from ctlearn.conftest import MODEL_FILE_FORMATS
from ctlearn.io import memory
from ctlearn.io.memory import RamStagingDir
from ctlearn.tools import predict_model as predict_model_mod
from ctlearn.tools.predict_stereo_model import StereoPredictCTLearnModel

# Columns that should be present in the output DL2 file
REQUIRED_COLUMNS = [
    "event_id",
    "obs_id",
    "CTLearnCameraReconstructor_tel_alt",
    "CTLearnCameraReconstructor_alt",
    "true_alt",
    "CTLearnCameraReconstructor_tel_az",
    "CTLearnCameraReconstructor_az",
    "true_az",
    "CTLearnClassifier_tel_prediction",
    "CTLearnClassifier_prediction",
    "true_shower_primary_id",
    "CTLearnRegressor_tel_energy",
    "CTLearnRegressor_energy",
    "true_energy",
    "CTLearnCameraReconstructor_tel_is_valid",
    "CTLearnCameraReconstructor_is_valid",
    "CTLearnClassifier_tel_is_valid",
    "CTLearnClassifier_is_valid",
    "CTLearnRegressor_tel_is_valid",
    "CTLearnRegressor_is_valid",
    "CTLearnCameraReconstructor_telescopes",
    "CTLearnClassifier_telescopes",
    "CTLearnRegressor_telescopes",
    "tels_with_trigger",
]


@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize(
    ("input_file_fixture", "input_suffix"),
    [
        ("dl1_gamma_file", "simulation"),
        ("dl1_obs_mock_file", "obs_mock"),
    ],
)
def test_predict_stereo_model_with_dl1_images(
    tmp_path,
    request,
    ctlearn_trained_dl1_stereo_models,
    input_file_fixture,
    input_suffix,
    framework,
):
    """
    Test training CTLearn stereo model using the DL1 gamma and proton files for all reconstruction tasks
    and predicting DL2 from DL1 images. Each test run gets its own isolated temp directories.
    """
    model_dir = tmp_path / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    dl2_dir = tmp_path / "dl2_output"
    dl2_dir.mkdir(parents=True, exist_ok=True)
    # Define telescope types and their available telescopes
    telescope_type = "MST"
    allowed_tels = [7, 13, 15]
    # Hardcopy the trained models to the model directory
    for reco_task in ["type", "energy", "skydirection"]:
        key = f"{framework}_{telescope_type}_{reco_task}"
        shutil.copy(
            ctlearn_trained_dl1_stereo_models[key],
            model_dir / f"ctlearn_stereo_model_{key}.{MODEL_FILE_FORMATS[framework]}",
        )
        model_file = (
            model_dir / f"ctlearn_stereo_model_{key}.{MODEL_FILE_FORMATS[framework]}"
        )
        assert model_file.exists(), f"Trained stereo model file not found for {key}"
    # Build command-line arguments
    argv = [
        f"--input_url={request.getfixturevalue(input_file_fixture)}",
        "--PredictCTLearnModel.batch_size=2",
        "--PredictCTLearnModel.stack_telescope_images=True",
        "--DLImageReader.mode=stereo",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        f"--DLImageReader.allowed_tels={allowed_tels}",
        "--dl1-features",
        "--no-dl1-images",
        "--no-true-images",
    ]
    output_file = (
        dl2_dir
        / f"gamma_{framework}_{telescope_type}_stereo_from_images_{input_suffix}.dl2.h5"
    )
    # Run Prediction tool
    assert (
        run_tool(
            StereoPredictCTLearnModel(),
            argv=argv
            + [
                f"--output={output_file}",
                f"--PredictCTLearnModel.load_type_model_from={model_dir}/ctlearn_stereo_model_{framework}_{telescope_type}_type.{MODEL_FILE_FORMATS[framework]}",
                f"--PredictCTLearnModel.load_energy_model_from={model_dir}/ctlearn_stereo_model_{framework}_{telescope_type}_energy.{MODEL_FILE_FORMATS[framework]}",
                f"--PredictCTLearnModel.load_skydirection_model_from={model_dir}/ctlearn_stereo_model_{framework}_{telescope_type}_skydirection.{MODEL_FILE_FORMATS[framework]}",
            ],
            cwd=tmp_path,
        )
        == 0
    )
    # Check that the output DL2 file was created
    assert output_file.exists(), "Output DL2 file not created"
    # Check that the created DL2 file can be read with the TableLoader
    with TableLoader(
        output_file, pointing=True, focal_length_choice="EQUIVALENT"
    ) as loader:
        # Check telescope-wise data
        tel_events = loader.read_telescope_events_by_id(
            telescopes=allowed_tels, dl1_parameters=True, dl2=True
        )
        for tel_id in allowed_tels:
            assert len(tel_events[tel_id]) > 0
            for col in REQUIRED_COLUMNS + [
                "tel_id",
                "hillas_intensity",
                "leakage_pixels_width_2",
                "telescope_pointing_azimuth",
                "telescope_pointing_altitude",
            ]:
                if "_tel_" in col:
                    continue
                if input_suffix == "obs_mock" and col.startswith("true_"):
                    continue
                if "CTLearnCameraReconstructor" in col:
                    col = col.replace(
                        "CTLearnCameraReconstructor", "CTLearnSkyReconstructor"
                    )
                assert col in tel_events[tel_id].colnames, (
                    f"{col} missing in DL2 file {output_file.name}"
                )
                assert tel_events[tel_id][col][0] is not np.nan, (
                    f"{col} has NaN values in DL2 file {output_file.name}"
                )
        # Check subarray-wise data
        subarray_events = loader.read_subarray_events(start=0, stop=2, dl2=True)
        assert len(subarray_events) > 0
        for col in REQUIRED_COLUMNS:
            if "_tel_" in col:
                continue
            if input_suffix == "obs_mock" and col.startswith("true_"):
                continue
            if "CTLearnCameraReconstructor" in col:
                col = col.replace(
                    "CTLearnCameraReconstructor", "CTLearnSkyReconstructor"
                )
            assert col in subarray_events.colnames, (
                f"{col} missing in DL2 file {output_file.name}"
            )
            assert subarray_events[col][0] is not np.nan, (
                f"{col} has NaN values in DL2 file {output_file.name}"
            )
    # Check that the DL1 feature table was created and contains the expected columns
    feature_table_path = f"{DL1_SUBARRAY_GROUP}/features/CTLearn"
    feature_table = read_table(output_file, feature_table_path)
    assert len(feature_table) > 0, (
        f"DL1 feature table missing or empty at {feature_table_path}"
    )
    for col in ["particletype", "energy", "geometry"]:
        assert f"CTLearn_{col}_feature_vectors" in feature_table.colnames, (
            f"{col} missing in DL1 feature table {feature_table_path}"
        )


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("dl1_features", [False, True])
def test_predict_stereo_single_pass_multi_model_parity(
    tmp_path,
    ctlearn_trained_dl1_stereo_models,
    dl1_gamma_file,
    framework,
    dl1_features,
    monkeypatch,
):
    """Verify multi-model stereo prediction reads dataset batches once and matches single-task outputs."""
    type_model = ctlearn_trained_dl1_stereo_models[f"{framework}_MST_type"]
    energy_model = ctlearn_trained_dl1_stereo_models[f"{framework}_MST_energy"]
    dir_model = ctlearn_trained_dl1_stereo_models[f"{framework}_MST_skydirection"]

    common_argv = [
        f"--input_url={dl1_gamma_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--PredictCTLearnModel.stack_telescope_images=True",
        "--DLImageReader.mode=stereo",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--DLImageReader.allowed_tels=[7, 13, 15]",
        "--no-dl1-images",
        "--no-true-images",
    ]
    if dl1_features:
        common_argv.append("--dl1-features")

    call_counts = []
    orig_generate = DLDataReader.generate_stereo_batch

    def counted_generate(self, batch_indices):
        call_counts[-1] += 1
        return orig_generate(self, batch_indices)

    monkeypatch.setattr(DLDataReader, "generate_stereo_batch", counted_generate)

    single_outputs = {}
    for task_flag, model_path in (
        ("type", type_model),
        ("energy", energy_model),
        ("skydirection", dir_model),
    ):
        call_counts.append(0)
        out_path = tmp_path / f"single_{task_flag}.dl2.h5"
        assert (
            run_tool(
                StereoPredictCTLearnModel(),
                argv=common_argv
                + [
                    f"--output={out_path}",
                    f"--PredictCTLearnModel.load_{task_flag}_model_from={model_path}",
                ],
                cwd=tmp_path,
            )
            == 0
        )
        single_outputs[task_flag] = out_path

    call_counts.append(0)
    multi_out = tmp_path / "multi.dl2.h5"
    assert (
        run_tool(
            StereoPredictCTLearnModel(),
            argv=common_argv
            + [
                f"--output={multi_out}",
                f"--PredictCTLearnModel.load_type_model_from={type_model}",
                f"--PredictCTLearnModel.load_energy_model_from={energy_model}",
                f"--PredictCTLearnModel.load_skydirection_model_from={dir_model}",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    assert call_counts[-1] == call_counts[0]
    assert call_counts[-1] > 0

    t_single = read_table(
        single_outputs["type"],
        f"{DL2_SUBARRAY_PARTICLETYPE_GROUP}/CTLearnClassifier",
    )
    t_multi = read_table(
        multi_out,
        f"{DL2_SUBARRAY_PARTICLETYPE_GROUP}/CTLearnClassifier",
    )
    assert np.allclose(
        t_multi["CTLearnClassifier_prediction"],
        t_single["CTLearnClassifier_prediction"],
        atol=1e-5,
        equal_nan=True,
    )

    e_single = read_table(
        single_outputs["energy"],
        f"{DL2_SUBARRAY_ENERGY_GROUP}/CTLearnRegressor",
    )
    e_multi = read_table(
        multi_out,
        f"{DL2_SUBARRAY_ENERGY_GROUP}/CTLearnRegressor",
    )
    assert (
        e_multi["CTLearnRegressor_energy"].unit
        == e_single["CTLearnRegressor_energy"].unit
    )
    assert np.allclose(
        np.asarray(e_multi["CTLearnRegressor_energy"], dtype=np.float64),
        np.asarray(e_single["CTLearnRegressor_energy"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )

    d_single = read_table(
        single_outputs["skydirection"],
        f"{DL2_SUBARRAY_GEOMETRY_GROUP}/CTLearnSkyReconstructor",
    )
    d_multi = read_table(
        multi_out,
        f"{DL2_SUBARRAY_GEOMETRY_GROUP}/CTLearnSkyReconstructor",
    )
    assert (
        d_multi["CTLearnSkyReconstructor_alt"].unit
        == d_single["CTLearnSkyReconstructor_alt"].unit
    )
    assert np.allclose(
        np.asarray(d_multi["CTLearnSkyReconstructor_alt"], dtype=np.float64),
        np.asarray(d_single["CTLearnSkyReconstructor_alt"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )
    assert (
        d_multi["CTLearnSkyReconstructor_az"].unit
        == d_single["CTLearnSkyReconstructor_az"].unit
    )
    assert np.allclose(
        np.asarray(d_multi["CTLearnSkyReconstructor_az"], dtype=np.float64),
        np.asarray(d_single["CTLearnSkyReconstructor_az"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )

    if dl1_features:
        f_multi = read_table(multi_out, f"{DL1_SUBARRAY_GROUP}/features/CTLearn")
        assert "CTLearn_particletype_feature_vectors" in f_multi.colnames
        assert "CTLearn_energy_feature_vectors" in f_multi.colnames
        assert "CTLearn_geometry_feature_vectors" in f_multi.colnames


def test_predict_stereo_load_in_memory_parity_provenance_and_fallback(
    tmp_path, ctlearn_trained_dl1_stereo_models, dl1_gamma_file, monkeypatch
):
    """Verify Stereo --load-in-memory parity, clean provenance/cleanup, and Tier 2 fallback."""
    disk_out = tmp_path / "stereo_disk.dl2.h5"
    ram_out = tmp_path / "stereo_ram.dl2.h5"
    fb_out = tmp_path / "stereo_fb.dl2.h5"
    base_argv = [
        f"--input_url={dl1_gamma_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--PredictCTLearnModel.stack_telescope_images=True",
        "--DLImageReader.mode=stereo",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--DLImageReader.allowed_tels=[7, 13, 15]",
        f"--type_model={ctlearn_trained_dl1_stereo_models['PyTorch_MST_type']}",
        f"--energy_model={ctlearn_trained_dl1_stereo_models['PyTorch_MST_energy']}",
        f"--skydirection_model={ctlearn_trained_dl1_stereo_models['PyTorch_MST_skydirection']}",
        "--dl1-features",
        "--overwrite",
    ]
    assert (
        run_tool(
            StereoPredictCTLearnModel(),
            argv=[*base_argv, f"--output={disk_out}", "--no-load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )

    fake_shm = None
    if memory.get_shm_free_bytes() is None:
        fake_shm = tmp_path / "fake_shm"
        fake_shm.mkdir()
        monkeypatch.setattr(
            predict_model_mod,
            "get_shm_free_bytes",
            lambda shm_dir=fake_shm: memory.get_shm_free_bytes(fake_shm),
        )

    staged_roots = []
    orig_init = RamStagingDir.__init__

    def tracked_init(self, *args, **kwargs):
        if fake_shm is not None and not args and "shm_dir" not in kwargs:
            kwargs["shm_dir"] = fake_shm
        orig_init(self, *args, **kwargs)
        staged_roots.append(self.root)

    monkeypatch.setattr(RamStagingDir, "__init__", tracked_init)

    Provenance().clear()
    prov_log = tmp_path / "stereo_ram.provenance.log"
    assert (
        run_tool(
            StereoPredictCTLearnModel(),
            argv=[
                *base_argv,
                f"--output={ram_out}",
                f"--provenance-log={prov_log}",
                "--load-in-memory",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    assert staged_roots
    assert all(not root.exists() for root in staged_roots)
    prov_text = prov_log.read_text()
    assert str(dl1_gamma_file) in prov_text
    assert str(ram_out) in prov_text
    assert "ctlearn_ram_" not in prov_text

    for table_path in (
        f"{DL2_SUBARRAY_PARTICLETYPE_GROUP}/CTLearnClassifier",
        f"{DL2_SUBARRAY_ENERGY_GROUP}/CTLearnRegressor",
        f"{DL2_SUBARRAY_GEOMETRY_GROUP}/CTLearnSkyReconstructor",
        f"{DL1_SUBARRAY_GROUP}/features/CTLearn",
    ):
        td = read_table(disk_out, table_path)
        tr = read_table(ram_out, table_path)
        for col in td.colnames:
            if np.issubdtype(td[col].dtype, np.floating):
                assert np.allclose(tr[col], td[col], atol=1e-5, equal_nan=True)
            else:
                assert np.array_equal(tr[col], td[col])

    # Tier 2 fallback when /dev/shm is unavailable
    monkeypatch.setattr(predict_model_mod, "get_shm_free_bytes", lambda *a, **kw: None)
    assert (
        run_tool(
            StereoPredictCTLearnModel(),
            argv=[*base_argv, f"--output={fb_out}", "--load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )
    e_disk = read_table(disk_out, f"{DL2_SUBARRAY_ENERGY_GROUP}/CTLearnRegressor")
    e_fb = read_table(fb_out, f"{DL2_SUBARRAY_ENERGY_GROUP}/CTLearnRegressor")
    assert np.allclose(
        np.asarray(e_fb["CTLearnRegressor_energy"], dtype=np.float64),
        np.asarray(e_disk["CTLearnRegressor_energy"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )
