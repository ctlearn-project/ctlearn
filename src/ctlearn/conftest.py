"""
common pytest fixtures for tests in ctlearn.
"""

import os
import shutil
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np
import pytest
import tables
from astropy import units as u
from astropy.table import Column, Table
from ctapipe.core import Provenance, run_tool
from ctapipe.io import read_table, write_table
from ctapipe.io.hdf5dataformat import (
    DL0_TEL_POINTING_GROUP,
    DL0_TEL_TRIGGER_TABLE,
    DL1_TEL_TRIGGER_TABLE,
    FIXED_POINTING_GROUP,
    SIMULATION_GROUP,
    SIMULATION_RUN_TABLE,
)
from ctapipe.io.metadata import ProductMetadata as _ProductMetadata
from ctapipe.io.metadata import read_ctao_metadata, write_product_metadata_hdf5
from ctapipe.tools.process import ProcessorTool
from ctapipe.utils import get_dataset_path
from filelock import FileLock
from traitlets.config.loader import Config

from ctlearn.tools.keras.train_model import TrainCTLearnKerasModel
from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel
from ctlearn.tools.utils import get_lst1_subarray_description

TRAINING_TOOLS = {"Keras": TrainCTLearnKerasModel, "PyTorch": TrainCTLearnPyTorchModel}
MODEL_FILE_FORMATS = {"Keras": "keras", "PyTorch": "pth"}

# Compact backbone and head defaults for fast CPU/CI training and E2E tests.
# Filter counts stay multiples of 16 for SIMD/oneDNN stability.
FAST_TEST_MODEL_CONFIG = {
    "ResNet": {
        "residual_block_type": "basic",
        "architecture": [
            {"filters": 16, "blocks": 1},
            {"filters": 32, "blocks": 1},
        ],
        "attention_reduction_ratio": 4,
        "head_layers": {
            "type": [16, 2],
            "energy": [16, 1],
            "cameradirection": [16, 2],
            "skydirection": [16, 2],
        },
    },
    "SingleCNN": {
        "architecture": [
            {"filters": 16, "kernel_size": 3, "number": 1},
            {"filters": 32, "kernel_size": 3, "number": 1},
        ],
        "attention_reduction_ratio": 4,
        "head_layers": {
            "type": [16, 2],
            "energy": [16, 1],
            "cameradirection": [16, 2],
            "skydirection": [16, 2],
        },
    },
}


def _shared_session_dir(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    """Return a session directory shared across ``pytest-xdist`` workers when active."""
    if os.environ.get("PYTEST_XDIST_WORKER"):
        shared = tmp_path_factory.getbasetemp().parent / f"shared_{name}"
        shared.mkdir(parents=True, exist_ok=True)
        return shared
    return tmp_path_factory.mktemp(name)


def _build_once(
    target_path: Path | str,
    build_fn: Callable[[Path], None],
    *,
    lock_path: Path | str | None = None,
    done_path: Path | str | None = None,
) -> Path:
    """Build ``target_path`` at most once across processes using a lock and ``.done`` marker."""
    target = Path(target_path)
    lock_file = Path(lock_path) if lock_path is not None else Path(f"{target}.lock")
    done_marker = (
        Path(done_path)
        if done_path is not None
        else target.with_name(f"{target.name}.done")
    )
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    if lock_path is None:
        target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_file)):
        if target.exists() and done_marker.exists():
            return target
        build_fn(target)
        if not target.exists():
            raise RuntimeError(f"Expected fixture artifact '{target}' to be created.")
        done_marker.write_text("ok\n", encoding="utf-8")
        return target


class _LazyTrainedModelRegistry(Mapping[str, Path]):
    """Lazy, xdist-safe mapping that trains a fixture model only when its key is requested."""

    def __init__(
        self,
        valid_specs: Mapping[str, tuple[str, str, str]],
        base_dir: Path,
        builder: Callable[[str, str, str, str, Path], Path],
    ) -> None:
        self._valid_specs = dict(valid_specs)
        self._base_dir = Path(base_dir)
        self._builder = builder
        self._cache: dict[str, Path] = {}

    def __getitem__(self, key: str) -> Path:
        if key in self._cache:
            return self._cache[key]
        if key not in self._valid_specs:
            raise KeyError(key)

        framework, telescope_type, reco_task = self._valid_specs[key]
        slug = f"ctlearn_{framework}_{telescope_type}_{reco_task}"
        output_dir = self._base_dir / slug
        model_path = output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"

        def _build_target(target: Path) -> None:
            prov = Provenance()
            saved_activities = list(getattr(prov, "_activities", []))
            saved_finished = list(getattr(prov, "_finished_activities", []))
            try:
                if output_dir.exists():
                    shutil.rmtree(output_dir)
                built = Path(
                    self._builder(key, framework, telescope_type, reco_task, output_dir)
                )
                if built != target:
                    raise RuntimeError(
                        f"Registry builder produced '{built}', expected '{target}'."
                    )
            finally:
                if hasattr(prov, "_activities"):
                    prov._activities = saved_activities
                if hasattr(prov, "_finished_activities"):
                    prov._finished_activities = saved_finished

        built_path = _build_once(
            model_path,
            _build_target,
            lock_path=self._base_dir / f".{slug}.lock",
            done_path=self._base_dir / f".{slug}.done",
        )
        self._cache[key] = built_path
        return built_path

    def __iter__(self) -> Iterator[str]:
        return iter(self._valid_specs)

    def __len__(self) -> int:
        return len(self._valid_specs)

    def __contains__(self, key: object) -> bool:
        return key in self._valid_specs

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(keys={list(self._valid_specs)}, "
            f"built={list(self._cache)})"
        )


def _prepare_input_dir(source_file: Path, target_dir: Path) -> Path:
    """Copy a session input file into ``target_dir`` at most once across workers."""
    staged = target_dir / source_file.name

    def _copy(dst: Path) -> None:
        tmp_dst = target_dir / f".tmp_{os.getpid()}_{dst.name}"
        shutil.copy(source_file, tmp_dst)
        tmp_dst.replace(dst)

    _build_once(staged, _copy)
    return target_dir


def _isolated_work_dir(base_dir: Path, name: str) -> Path:
    """Create a per-step working directory so concurrent tools never collide on cwd."""
    work_dir = base_dir / f".work_{name}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


@pytest.fixture(scope="session", autouse=True)
def enable_ctapipe_test_data_server():
    """Enable ctapipe's test-data service only for the test session."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("CTAPIPE_ENABLE_TEST_DATA_SERVER", "1")
        yield


@pytest.fixture(scope="session")
def gamma_simtel_path(tmp_path_factory):
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / "gamma_test_large.simtel.gz.lock")):
        return get_dataset_path("gamma_test_large.simtel.gz")


@pytest.fixture(scope="session")
def proton_simtel_path(tmp_path_factory):
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / "proton_test.simtel.zst.lock")):
        return get_dataset_path(
            "proton_20deg_0deg_run4___cta-prod5-paranal_desert-2147m-Paranal-dark-100evts.simtel.zst"
        )


@pytest.fixture(scope="session")
def dl1_tmp_path(tmp_path_factory):
    """Temporary directory for global dl1 test data"""
    return _shared_session_dir(tmp_path_factory, "dl1_")


@pytest.fixture(scope="session")
def r1_tmp_path(tmp_path_factory):
    """Temporary directory for global r1 test data"""
    return _shared_session_dir(tmp_path_factory, "r1_")


def _create_mock_lst1_dl1_file(
    output_path: str | Path,
    n_events: int = 4,
    random_seed: int | None = 0,
) -> Path:
    """Write a minimal DL1 file with fake data compatible with the LST1PredictionTool."""

    rng = np.random.default_rng(random_seed)
    output_path = Path(output_path)

    subarray = get_lst1_subarray_description()
    tel_id = 1
    n_pixels = subarray.tel[tel_id].camera.geometry.n_pixels

    obs_id = 1
    event_ids = np.arange(1, n_events + 1, dtype=np.int64)

    # Fake per-pixel data
    image = rng.uniform(80, 150, size=(n_events, n_pixels)).astype(np.float32)
    image_mask = rng.integers(0, 2, size=(n_events, n_pixels), dtype=bool)
    peak_time = rng.normal(5.0, 0.5, size=(n_events, n_pixels)).astype(np.float32)

    image_table = Table()
    image_table["obs_id"] = np.full(n_events, obs_id, dtype=np.int64)
    image_table["event_id"] = event_ids
    image_table["tel_id"] = np.full(n_events, tel_id, dtype=np.int16)
    image_table.add_column(
        Column(image, name="image", dtype=np.float32, shape=(n_pixels,))
    )
    image_table.add_column(
        Column(image_mask, name="image_mask", dtype=bool, shape=(n_pixels,))
    )
    image_table.add_column(
        Column(peak_time, name="peak_time", dtype=np.float32, shape=(n_pixels,))
    )

    # DL1 parameter columns required by LST1PredictionTool
    parameter_table = Table()
    parameter_table["obs_id"] = np.full(n_events, obs_id, dtype=np.int64)
    parameter_table["event_id"] = event_ids
    parameter_table["tel_id"] = np.full(n_events, tel_id, dtype=np.int16)
    parameter_table["intensity"] = rng.uniform(90, 140, size=n_events)
    parameter_table["x"] = rng.normal(0.0, 0.05, size=n_events)
    parameter_table["y"] = rng.normal(0.0, 0.05, size=n_events)
    parameter_table["phi"] = rng.uniform(-np.pi, np.pi, size=n_events)
    parameter_table["psi"] = rng.uniform(-np.pi, np.pi, size=n_events)
    parameter_table["length"] = rng.uniform(0.05, 0.15, size=n_events)
    parameter_table["length_uncertainty"] = rng.uniform(0.001, 0.003, size=n_events)
    parameter_table["width"] = rng.uniform(0.02, 0.08, size=n_events)
    parameter_table["width_uncertainty"] = rng.uniform(0.001, 0.003, size=n_events)
    parameter_table["skewness"] = rng.normal(0.0, 0.2, size=n_events)
    parameter_table["kurtosis"] = rng.normal(0.0, 0.2, size=n_events)
    parameter_table["time_gradient"] = rng.normal(0.0, 0.01, size=n_events)
    parameter_table["intercept"] = rng.normal(0.0, 0.01, size=n_events)
    parameter_table["n_pixels"] = np.full(n_events, n_pixels, dtype=np.int16)
    parameter_table["n_islands"] = np.zeros(n_events, dtype=np.int16)
    parameter_table["event_type"] = np.full(n_events, 32, dtype=np.int16)
    parameter_table["az_tel"] = np.full(n_events, 1.0)
    parameter_table["alt_tel"] = np.full(n_events, 1.2)
    parameter_table["dragon_time"] = np.linspace(1_700_000_000, 1_700_000_300, n_events)

    # Write to DL1 file the subarray description, image and parameter tables
    subarray.to_hdf(output_path, overwrite=True)
    write_table(
        image_table,
        output_path,
        "/dl1/event/telescope/image/LST_LSTCam",
        overwrite=True,
    )
    write_table(
        parameter_table,
        output_path,
        "/dl1/event/telescope/parameters/LST_LSTCam",
        overwrite=True,
    )
    with tables.open_file(output_path, mode="a") as output_file:
        image_table_node = output_file.get_node("/dl1/event/telescope/image/LST_LSTCam")
        image_attrs = image_table_node._v_attrs
        image_attrs.CTAFIELD_3_TRANSFORM_SCALE = 0.0
        image_attrs.CTAFIELD_3_TRANSFORM_OFFSET = 0
        image_attrs.CTAFIELD_4_TRANSFORM_SCALE = 0.0
        image_attrs.CTAFIELD_4_TRANSFORM_OFFSET = 0
        image_table_node.flush()
    return output_path


def _run_processor_once(
    output: Path,
    simtel_path: Path | str,
    work_base: Path,
    work_tag: str,
    extra_args: list[str],
) -> Path:
    """Run ``ProcessorTool`` at most once to produce ``output`` across xdist workers."""

    def _build(target: Path) -> None:
        if target.exists():
            target.unlink()
        argv = [
            f"--input={simtel_path}",
            f"--output={target}",
            *extra_args,
            "--SimTelEventSource.focal_length_choice=EQUIVALENT",
        ]
        if _ProductMetadata is not None:
            argv.append("--ProductMetadata.instance=site_id=CTAO-South")
        work_cwd = _isolated_work_dir(work_base, work_tag)
        assert run_tool(ProcessorTool(), argv=argv, cwd=work_cwd) == 0

    return _build_once(output, _build)


def _make_training_config() -> Config:
    """Return compact model config with disabled quality cuts for session fixture models."""
    return Config(
        {
            **FAST_TEST_MODEL_CONFIG,
            "TableQualityQuery": {"quality_criteria": []},
        }
    )


@pytest.fixture(scope="session")
def mock_lst1_dl1_file(tmp_path_factory):
    """Path to a session-scoped mock LST-1 DL1 HDF5 file for tests."""

    shared_dir = _shared_session_dir(tmp_path_factory, "mock_lst1")
    output = shared_dir / "mock_lst1_dl1.h5"
    return _build_once(output, _create_mock_lst1_dl1_file)


@pytest.fixture(scope="session")
def dl1_gamma_tel2_file(dl1_tmp_path, gamma_simtel_path):
    """
    DL1 file containing both images and parameters from a gamma simulation set.
    """
    return _run_processor_once(
        dl1_tmp_path / "gamma_tel2.dl1.h5",
        gamma_simtel_path,
        dl1_tmp_path,
        "dl1_gamma_tel2",
        ["--allowed-tels=2", "--max-events=10", "--write-images"],
    )


@pytest.fixture(scope="session")
def dl1_gamma_file(dl1_tmp_path, gamma_simtel_path):
    """
    DL1 file containing both images and parameters from a gamma simulation set.
    """
    return _run_processor_once(
        dl1_tmp_path / "gamma.dl1.h5",
        gamma_simtel_path,
        dl1_tmp_path,
        "dl1_gamma",
        ["--write-images"],
    )


@pytest.fixture(scope="session")
def dl1_obs_mock_file(dl1_tmp_path, dl1_gamma_file):
    """
    DL1 file containing both images and parameters from a mock observation.
    """
    output = dl1_tmp_path / "dl1_obs_mock_file.dl1.h5"

    def _build(target: Path) -> None:
        staged = dl1_tmp_path / f".tmp_{os.getpid()}_{target.name}"
        shutil.copy(dl1_gamma_file, staged)
        # Read the trigger table to get the unique telescope IDs and their pointing information
        ctao_metadata = read_ctao_metadata(staged)
        if int(ctao_metadata.model.version.split(".")[0].replace("v", "")) >= 8:
            trigger_table = read_table(dl1_gamma_file, path=DL0_TEL_TRIGGER_TABLE)
        else:
            trigger_table = read_table(dl1_gamma_file, path=DL1_TEL_TRIGGER_TABLE)
        tel_ids = np.unique(trigger_table["tel_id"])
        time = trigger_table["time"][[0, -1]]
        # Mimic an observation of 20 mins duration by adjusting the time range for the tel pointing tables
        time[0] -= 20 * u.min
        for tel_id in tel_ids:
            tel_pointing = read_table(
                dl1_gamma_file, path=f"{FIXED_POINTING_GROUP}/tel_{tel_id:03d}"
            )
            azimuth = tel_pointing["telescope_pointing_azimuth"][0]
            altitude = tel_pointing["telescope_pointing_altitude"][0]
            tel_pointing_table = Table(
                {
                    "time": time,
                    "azimuth": [azimuth, azimuth] * u.rad,
                    "altitude": [altitude, altitude] * u.rad,
                }
            )
            write_table(
                tel_pointing_table,
                staged,
                f"{DL0_TEL_POINTING_GROUP}/tel_{tel_id:03d}",
            )
        # Modify the file to mimic an observation file
        ctao_metadata.data.type = "Observation"
        with tables.open_file(staged, mode="r+") as h5_file:
            write_product_metadata_hdf5(
                product=ctao_metadata,
                h5file=h5_file,
                remove_legacy=True,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", tables.NaturalNameWarning)
            with tables.open_file(staged, mode="r+") as h5_file:
                # Remove simulation-related group to mimic an observation file
                pointing_group = FIXED_POINTING_GROUP.rsplit("/", maxsplit=1)[0]
                simulation_run_group = SIMULATION_RUN_TABLE.rsplit("/", maxsplit=1)[0]
                for group in [SIMULATION_GROUP, simulation_run_group, pointing_group]:
                    if group in h5_file:
                        h5_file.remove_node(group, recursive=True)
        shutil.move(staged, target)

    return _build_once(output, _build)


@pytest.fixture(scope="session")
def dl1_proton_file(dl1_tmp_path, proton_simtel_path):
    """
    DL1 file containing both images and parameters from a proton simulation set.
    """
    return _run_processor_once(
        dl1_tmp_path / "proton.dl1.h5",
        proton_simtel_path,
        dl1_tmp_path,
        "dl1_proton",
        ["--write-images"],
    )


@pytest.fixture(scope="session")
def r1_gamma_file(r1_tmp_path, gamma_simtel_path):
    """
    R1 file containing both waveforms and parameters from a gamma simulation set.
    """
    return _run_processor_once(
        r1_tmp_path / "gamma.r1.h5",
        gamma_simtel_path,
        r1_tmp_path,
        "r1_gamma",
        [
            "--DataWriter.write_r1_waveforms=True",
            "--SimTelEventSource.allowed_tels=[1, 2]",
        ],
    )


@pytest.fixture(scope="session")
def r1_proton_file(r1_tmp_path, proton_simtel_path):
    """
    R1 file containing both waveforms and parameters from a proton simulation set.
    """
    # Restrict to two LSTs for R1 tests to reduce computational load
    return _run_processor_once(
        r1_tmp_path / "proton.r1.h5",
        proton_simtel_path,
        r1_tmp_path,
        "r1_proton",
        [
            "--DataWriter.write_r1_waveforms=True",
            "--SimTelEventSource.allowed_tels=[1, 2]",
        ],
    )


@pytest.fixture(scope="session")
def ctlearn_trained_r1_mono_models(r1_gamma_file, r1_proton_file, tmp_path_factory):
    """
    Lazy session registry for CTLearn R1 mono models across reconstruction tasks.
    """
    base_dir = _shared_session_dir(tmp_path_factory, "ctlearn_r1_mono_models")
    telescope_type = "LST"
    valid_specs = {
        f"{framework}_{telescope_type}_{reco_task}": (
            framework,
            telescope_type,
            reco_task,
        )
        for reco_task in ["type", "energy", "cameradirection", "skydirection"]
        for framework in TRAINING_TOOLS
    }

    def _builder(
        key: str,
        framework: str,
        tel_type: str,
        reco_task: str,
        output_dir: Path,
    ) -> Path:
        signal_dir = _prepare_input_dir(r1_gamma_file, base_dir / "gamma_r1")
        argv = [
            f"--signal={signal_dir}",
            "--pattern-signal=*.r1.h5",
            f"--reco={reco_task}",
            f"--output={output_dir}",
            "--TrainCTLearnModel.n_epochs=1",
            "--TrainCTLearnModel.batch_size=2",
            "--TrainCTLearnModel.dl1dh_reader_type=DLWaveformReader",
            "--DLWaveformReader.sequence_length=5",
            "--DLWaveformReader.focal_length_choice=EQUIVALENT",
        ]
        if reco_task == "type":
            background_dir = _prepare_input_dir(r1_proton_file, base_dir / "proton_r1")
            argv.extend(
                [
                    f"--background={background_dir}",
                    "--pattern-background=*.r1.h5",
                    "--DLWaveformReader.subarray_check=telescopes",
                ]
            )
        if framework == "PyTorch":
            argv.append("--TrainCTLearnPyTorchModel.num_workers=2")

        work_cwd = _isolated_work_dir(base_dir, key)
        assert (
            run_tool(
                TRAINING_TOOLS[framework](config=_make_training_config()),
                argv=argv,
                cwd=work_cwd,
            )
            == 0
        )
        return output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"

    return _LazyTrainedModelRegistry(valid_specs, base_dir, _builder)


@pytest.fixture(scope="session")
def ctlearn_trained_dl1_mono_models(dl1_gamma_file, dl1_proton_file, tmp_path_factory):
    """
    Lazy session registry for CTLearn DL1 mono models across telescope types and tasks.
    """
    base_dir = _shared_session_dir(tmp_path_factory, "ctlearn_dl1_mono_models")
    telescope_types = {
        "LST": [1, 2],
        "MST": [7, 13, 15, 16, 17, 19],
    }
    image_mapper_types = {
        "LST": "BilinearMapper",
        "MST": "OversamplingMapper",
    }
    valid_specs = {
        f"{framework}_{telescope_type}_{reco_task}": (
            framework,
            telescope_type,
            reco_task,
        )
        for telescope_type in telescope_types
        for reco_task in ["type", "energy", "cameradirection", "skydirection"]
        for framework in TRAINING_TOOLS
    }

    def _builder(
        key: str,
        framework: str,
        telescope_type: str,
        reco_task: str,
        output_dir: Path,
    ) -> Path:
        signal_dir = _prepare_input_dir(dl1_gamma_file, base_dir / "gamma_dl1")
        argv = [
            f"--signal={signal_dir}",
            "--pattern-signal=*.dl1.h5",
            f"--reco={reco_task}",
            f"--output={output_dir}",
            "--TrainCTLearnModel.n_epochs=1",
            "--TrainCTLearnModel.batch_size=2",
            "--DLImageReader.focal_length_choice=EQUIVALENT",
            f"--DLImageReader.allowed_tels={telescope_types[telescope_type]}",
        ]
        if reco_task == "type":
            background_dir = _prepare_input_dir(
                dl1_proton_file, base_dir / "proton_dl1"
            )
            argv.extend(
                [
                    f"--background={background_dir}",
                    "--pattern-background=*.dl1.h5",
                    "--DLImageReader.subarray_check=telescopes",
                    f"--DLImageReader.image_mapper_type={image_mapper_types[telescope_type]}",
                ]
            )
        work_cwd = _isolated_work_dir(base_dir, key)
        assert (
            run_tool(
                TRAINING_TOOLS[framework](config=_make_training_config()),
                argv=argv,
                cwd=work_cwd,
            )
            == 0
        )
        return output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"

    return _LazyTrainedModelRegistry(valid_specs, base_dir, _builder)


@pytest.fixture(scope="session")
def ctlearn_trained_dl1_stereo_models(
    dl1_gamma_file, dl1_proton_file, tmp_path_factory
):
    """
    Lazy session registry for CTLearn DL1 stereo models across reconstruction tasks.
    """
    base_dir = _shared_session_dir(tmp_path_factory, "ctlearn_dl1_stereo_models")
    telescope_type = "MST"
    allowed_tels = [7, 13, 15]
    valid_specs = {
        f"{framework}_{telescope_type}_{reco_task}": (
            framework,
            telescope_type,
            reco_task,
        )
        for reco_task in ["type", "energy", "skydirection"]
        for framework in TRAINING_TOOLS
    }

    def _builder(
        key: str,
        framework: str,
        tel_type: str,
        reco_task: str,
        output_dir: Path,
    ) -> Path:
        signal_dir = _prepare_input_dir(dl1_gamma_file, base_dir / "gamma_dl1")
        argv = [
            f"--signal={signal_dir}",
            "--pattern-signal=*.dl1.h5",
            f"--reco={reco_task}",
            f"--output={output_dir}",
            "--TrainCTLearnModel.n_epochs=1",
            "--TrainCTLearnModel.batch_size=2",
            "--TrainCTLearnModel.stack_telescope_images=True",
            "--DLImageReader.mode=stereo",
            "--DLImageReader.focal_length_choice=EQUIVALENT",
            f"--DLImageReader.allowed_tels={allowed_tels}",
        ]
        if reco_task == "type":
            background_dir = _prepare_input_dir(
                dl1_proton_file, base_dir / "proton_dl1"
            )
            argv.extend(
                [
                    f"--background={background_dir}",
                    "--pattern-background=*.dl1.h5",
                    "--DLImageReader.subarray_check=telescopes",
                ]
            )
        work_cwd = _isolated_work_dir(base_dir, key)
        assert (
            run_tool(
                TRAINING_TOOLS[framework](config=_make_training_config()),
                argv=argv,
                cwd=work_cwd,
            )
            == 0
        )
        return output_dir / f"ctlearn_model.{MODEL_FILE_FORMATS[framework]}"

    return _LazyTrainedModelRegistry(valid_specs, base_dir, _builder)
