import shutil

import numpy as np
import pytest
from ctapipe.core import Provenance, run_tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.io import TableLoader, read_table
from ctapipe.io.hdf5dataformat import (
    DL1_TEL_GROUP,
    DL2_TEL_ENERGY_GROUP,
    DL2_TEL_GEOMETRY_GROUP,
    DL2_TEL_PARTICLETYPE_GROUP,
)
from dl1_data_handler.io.reader.base import DLDataReader
from traitlets.config.loader import Config

from ctlearn.conftest import MODEL_FILE_FORMATS
from ctlearn.io import memory
from ctlearn.io.memory import RamStagingDir
from ctlearn.tools import predict_model as predict_model_mod
from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel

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


@pytest.mark.verifies_usecase("DPPS-UC-130-1.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_predict_mono_model_with_r1_waveforms(
    tmp_path, ctlearn_trained_r1_mono_models, r1_gamma_file, framework
):
    """
    Test training CTLearn mono model using the R1 gamma and proton files for all reconstruction tasks
    and predicting DL2 from R1 waveforms. Each test run gets its own isolated temp directories.
    """
    model_dir = tmp_path / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    dl2_dir = tmp_path / "dl2_output"
    dl2_dir.mkdir(parents=True, exist_ok=True)
    # Define telescope types and their available telescopes
    telescope_type = "LST"
    available_tels = [1, 2]
    # Hardcopy the trained models to the model directory
    for reco_task in ["type", "energy", "cameradirection"]:
        key = f"{framework}_{telescope_type}_{reco_task}"
        shutil.copy(
            ctlearn_trained_r1_mono_models[key],
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}",
        )
        model_file = (
            model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}"
        )
        assert model_file.exists(), f"Trained mono model file not found for {key}"
    # Build command-line arguments
    argv = [
        f"--input_url={r1_gamma_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--PredictCTLearnModel.dl1dh_reader_type=DLWaveformReader",
        "--DLWaveformReader.sequence_length=5",
        "--DLWaveformReader.focal_length_choice=EQUIVALENT",
        "--no-r1-waveforms",
        "--dl2-telescope",
    ]
    output_file = (
        dl2_dir / f"gamma_{framework}_{telescope_type}_mono_from_waveforms.dl2.h5"
    )
    # Run Prediction tool
    assert (
        run_tool(
            MonoPredictCTLearnModel(),
            argv=argv
            + [
                f"--output={output_file}",
                f"--PredictCTLearnModel.load_type_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_type.{MODEL_FILE_FORMATS[framework]}",
                f"--PredictCTLearnModel.load_energy_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_energy.{MODEL_FILE_FORMATS[framework]}",
                f"--PredictCTLearnModel.load_cameradirection_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_cameradirection.{MODEL_FILE_FORMATS[framework]}",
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
            telescopes=available_tels, dl1_parameters=True, dl2=True
        )
        for tel_id in available_tels:
            assert len(tel_events[tel_id]) > 0
            for col in REQUIRED_COLUMNS + [
                "tel_id",
                "hillas_intensity",
                "leakage_pixels_width_2",
                "telescope_pointing_azimuth",
                "telescope_pointing_altitude",
            ]:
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
            assert col in subarray_events.colnames, (
                f"{col} missing in DL2 file {output_file.name}"
            )
            assert subarray_events[col][0] is not np.nan, (
                f"{col} has NaN values in DL2 file {output_file.name}"
            )


@pytest.mark.verifies_usecase("DPPS-UC-130-1.2.2")
@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("dl2_tel_flag", ["dl2-telescope", "no-dl2-telescope"])
@pytest.mark.parametrize(
    ("input_file_fixture", "input_suffix"),
    [
        ("dl1_gamma_file", "simulation"),
        ("dl1_gamma_tel2_file", "simulation_singleLST"),
        ("dl1_obs_mock_file", "obs_mock"),
    ],
)
def test_predict_mono_model_with_dl1_images(
    tmp_path,
    request,
    ctlearn_trained_dl1_mono_models,
    input_file_fixture,
    input_suffix,
    framework,
    dl2_tel_flag,
):
    """
    Test training CTLearn model using the DL1 gamma and proton files for all reconstruction tasks
    and predicting DL2 from DL1 images. Each test run gets its own isolated temp directories.
    """
    model_dir = tmp_path / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    dl2_dir = tmp_path / "dl2_output"
    dl2_dir.mkdir(parents=True, exist_ok=True)
    # Define telescope types and their allowed telescopes
    telescope_types = {
        "LST": [2],
        "MST": [7, 13, 15, 16, 17, 19],
        # "SST": [30, 37, 43, 44, 53],
    }
    image_mapper_types = {
        "LST": "BilinearMapper",
        "MST": "OversamplingMapper",
        # "SST": "SquareMapper",
    }
    # Hardcopy the trained models to the model directory
    for telescope_type in telescope_types.keys():
        # Skip MST and SST for the file with one single LST since they are not present in the simulated data
        if telescope_type != "LST" and input_suffix == "simulation_singleLST":
            continue
        for reco_task in ["type", "energy", "cameradirection"]:
            key = f"{framework}_{telescope_type}_{reco_task}"
            shutil.copy(
                ctlearn_trained_dl1_mono_models[key],
                model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}",
            )
            model_file = (
                model_dir / f"ctlearn_mono_model_{key}.{MODEL_FILE_FORMATS[framework]}"
            )
            assert model_file.exists(), f"Trained mono model file not found for {key}"
    # Build command-line arguments
    argv = [
        f"--input_url={request.getfixturevalue(input_file_fixture)}",
        "--PredictCTLearnModel.batch_size=2",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--dl1-features",
        "--no-dl1-images",
        "--no-true-images",
        f"--{dl2_tel_flag}",
    ]
    for telescope_type, allowed_tels in telescope_types.items():
        # Skip MST and SST for the file with one single LST since they are not present in the simulated data
        if telescope_type != "LST" and input_suffix == "simulation_singleLST":
            continue
        output_file = (
            dl2_dir
            / f"gamma_{dl2_tel_flag}_{telescope_type}_{framework}_mono_from_images_{input_suffix}.dl2.h5"
        )
        # Run Prediction tool
        assert (
            run_tool(
                MonoPredictCTLearnModel(),
                argv=argv
                + [
                    f"--output={output_file}",
                    f"--DLImageReader.allowed_tels={allowed_tels}",
                    f"--DLImageReader.image_mapper_type={image_mapper_types[telescope_type]}",
                    f"--PredictCTLearnModel.load_type_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_type.{MODEL_FILE_FORMATS[framework]}",
                    f"--PredictCTLearnModel.load_energy_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_energy.{MODEL_FILE_FORMATS[framework]}",
                    f"--PredictCTLearnModel.load_cameradirection_model_from={model_dir}/ctlearn_mono_model_{framework}_{telescope_type}_cameradirection.{MODEL_FILE_FORMATS[framework]}",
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
                    if dl2_tel_flag == "no-dl2-telescope" and "_tel_" in col:
                        continue
                    if input_suffix == "obs_mock" and col.startswith("true_"):
                        continue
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
                assert col in subarray_events.colnames, (
                    f"{col} missing in DL2 file {output_file.name}"
                )
                assert subarray_events[col][0] is not np.nan, (
                    f"{col} has NaN values in DL2 file {output_file.name}"
                )


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
def test_predict_model_rejects_batch_larger_than_event_count(
    tmp_path, dl1_gamma_tel2_file, framework
):
    model_path = tmp_path / f"model.{MODEL_FILE_FORMATS[framework]}"
    model_path.touch()
    config = Config(
        {
            "TableQualityQuery": {"quality_criteria": []},
            "DLImageReader": {"focal_length_choice": "EQUIVALENT"},
        }
    )
    tool = MonoPredictCTLearnModel(config=config)
    tool.input_url = dl1_gamma_tel2_file
    tool.output_path = tmp_path / "output.h5"
    tool.load_type_model_from = model_path
    tool.batch_size = 16

    with pytest.raises(
        ToolConfigurationError,
        match="10 events are not enough to form a batch of size 16",
    ):
        tool.setup()


@pytest.mark.parametrize("framework", ["Keras", "PyTorch"])
@pytest.mark.parametrize("dl1_features", [False, True])
def test_predict_mono_single_pass_multi_model_parity(
    tmp_path,
    ctlearn_trained_dl1_mono_models,
    dl1_gamma_tel2_file,
    framework,
    dl1_features,
    monkeypatch,
):
    """Verify multi-model mono prediction reads dataset batches only once and matches single-task outputs."""
    type_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_type"]
    energy_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_energy"]
    dir_model = ctlearn_trained_dl1_mono_models[f"{framework}_LST_cameradirection"]

    common_argv = [
        f"--input_url={dl1_gamma_tel2_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        "--DLImageReader.allowed_tels=[2]",
        "--TableQualityQuery.quality_criteria=[]",
        "--no-dl1-images",
        "--no-true-images",
        "--dl2-telescope",
    ]
    if dl1_features:
        common_argv.append("--dl1-features")

    call_counts = []
    orig_generate = DLDataReader.generate_mono_batch

    def counted_generate(self, batch_indices):
        call_counts[-1] += 1
        return orig_generate(self, batch_indices)

    monkeypatch.setattr(DLDataReader, "generate_mono_batch", counted_generate)

    # Single-task baseline runs
    single_outputs = {}
    for task_flag, model_path in (
        ("type", type_model),
        ("energy", energy_model),
        ("cameradirection", dir_model),
    ):
        call_counts.append(0)
        out_path = tmp_path / f"single_{task_flag}.dl2.h5"
        assert (
            run_tool(
                MonoPredictCTLearnModel(),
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

    # Multi-model single-pass run
    call_counts.append(0)
    multi_out = tmp_path / "multi.dl2.h5"
    assert (
        run_tool(
            MonoPredictCTLearnModel(),
            argv=common_argv
            + [
                f"--output={multi_out}",
                f"--PredictCTLearnModel.load_type_model_from={type_model}",
                f"--PredictCTLearnModel.load_energy_model_from={energy_model}",
                f"--PredictCTLearnModel.load_cameradirection_model_from={dir_model}",
            ],
            cwd=tmp_path,
        )
        == 0
    )

    # Multi-model run must call generate_mono_batch the exact same number of times as 1 model
    assert call_counts[-1] == call_counts[0]
    assert call_counts[-1] > 0

    t_single = read_table(
        single_outputs["type"],
        f"{DL2_TEL_PARTICLETYPE_GROUP}/CTLearnClassifier/tel_002",
    )
    t_multi = read_table(
        multi_out,
        f"{DL2_TEL_PARTICLETYPE_GROUP}/CTLearnClassifier/tel_002",
    )
    assert np.allclose(
        t_multi["CTLearnClassifier_tel_prediction"],
        t_single["CTLearnClassifier_tel_prediction"],
        atol=1e-5,
        equal_nan=True,
    )

    e_single = read_table(
        single_outputs["energy"],
        f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_002",
    )
    e_multi = read_table(
        multi_out,
        f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_002",
    )
    assert (
        e_multi["CTLearnRegressor_tel_energy"].unit
        == e_single["CTLearnRegressor_tel_energy"].unit
    )
    assert np.allclose(
        np.asarray(e_multi["CTLearnRegressor_tel_energy"], dtype=np.float64),
        np.asarray(e_single["CTLearnRegressor_tel_energy"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )

    d_single = read_table(
        single_outputs["cameradirection"],
        f"{DL2_TEL_GEOMETRY_GROUP}/CTLearnCameraReconstructor/tel_002",
    )
    d_multi = read_table(
        multi_out,
        f"{DL2_TEL_GEOMETRY_GROUP}/CTLearnCameraReconstructor/tel_002",
    )
    assert (
        d_multi["CTLearnCameraReconstructor_tel_alt"].unit
        == d_single["CTLearnCameraReconstructor_tel_alt"].unit
    )
    assert np.allclose(
        np.asarray(d_multi["CTLearnCameraReconstructor_tel_alt"], dtype=np.float64),
        np.asarray(d_single["CTLearnCameraReconstructor_tel_alt"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )
    assert (
        d_multi["CTLearnCameraReconstructor_tel_az"].unit
        == d_single["CTLearnCameraReconstructor_tel_az"].unit
    )
    assert np.allclose(
        np.asarray(d_multi["CTLearnCameraReconstructor_tel_az"], dtype=np.float64),
        np.asarray(d_single["CTLearnCameraReconstructor_tel_az"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )

    if dl1_features:
        f_multi = read_table(multi_out, f"{DL1_TEL_GROUP}/features/CTLearn/tel_002")
        f_type = read_table(
            single_outputs["type"], f"{DL1_TEL_GROUP}/features/CTLearn/tel_002"
        )
        assert np.allclose(
            f_multi["CTLearn_tel_particletype_feature_vectors"],
            f_type["CTLearn_tel_particletype_feature_vectors"],
            atol=1e-5,
            equal_nan=True,
        )


def test_predict_mono_load_in_memory_parity_provenance_and_fallback(
    tmp_path, ctlearn_trained_dl1_mono_models, dl1_gamma_tel2_file, monkeypatch
):
    """Verify Mono --load-in-memory parity, clean provenance/cleanup, and Tier 2 fallback."""
    disk_out = tmp_path / "mono_disk.dl2.h5"
    ram_out = tmp_path / "mono_ram.dl2.h5"
    fb_out = tmp_path / "mono_fb.dl2.h5"
    base_argv = [
        f"--input_url={dl1_gamma_tel2_file}",
        "--PredictCTLearnModel.batch_size=2",
        "--DLImageReader.focal_length_choice=EQUIVALENT",
        f"--type_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_type']}",
        f"--energy_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_energy']}",
        f"--cameradirection_model={ctlearn_trained_dl1_mono_models['PyTorch_LST_cameradirection']}",
        "--dl1-features",
        "--dl2-telescope",
        "--overwrite",
    ]
    assert (
        run_tool(
            MonoPredictCTLearnModel(),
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

    prov = Provenance()
    prov.clear()
    prov_log = tmp_path / "mono_ram.provenance.log"
    assert (
        run_tool(
            MonoPredictCTLearnModel(),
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
    assert str(dl1_gamma_tel2_file) in prov_text
    assert str(ram_out) in prov_text
    assert "ctlearn_ram_" not in prov_text

    for table_path in (
        f"{DL2_TEL_PARTICLETYPE_GROUP}/CTLearnClassifier/tel_002",
        f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_002",
        f"{DL2_TEL_GEOMETRY_GROUP}/CTLearnCameraReconstructor/tel_002",
        f"{DL1_TEL_GROUP}/features/CTLearn/tel_002",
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
            MonoPredictCTLearnModel(),
            argv=[*base_argv, f"--output={fb_out}", "--load-in-memory"],
            cwd=tmp_path,
        )
        == 0
    )
    e_disk = read_table(disk_out, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_002")
    e_fb = read_table(fb_out, f"{DL2_TEL_ENERGY_GROUP}/CTLearnRegressor/tel_002")
    assert np.allclose(
        np.asarray(e_fb["CTLearnRegressor_tel_energy"], dtype=np.float64),
        np.asarray(e_disk["CTLearnRegressor_tel_energy"], dtype=np.float64),
        atol=1e-5,
        equal_nan=True,
    )
