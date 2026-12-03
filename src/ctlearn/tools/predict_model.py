"""
Base (abstract) tool to predict the gammaness, energy and arrival direction using ``CTLearnModel`` on R1/DL1 data using the ``DLDataReader`` and ``KerasSequence``/``PyTorchDataset``.
"""

__all__ = [
    "PredictCTLearnModel",
]

import atexit
import uuid
from contextlib import nullcontext

import numpy as np
import tables
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.table import (
    Table,
    join,
    unique,
    vstack,
)
from astropy.time import Time
from ctao_datamodel.models.dataproducts import Software
from ctapipe.coordinates import CameraFrame, NominalFrame
from ctapipe.core import Tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import (
    Bool,
    ComponentName,
    Dict,
    Int,
    Path,
    TraitError,
    classes_with_traits,
    flag,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.io import HDF5Merger, read_table, write_table
from ctapipe.io.datalevels import DataLevel
from ctapipe.io.hdf5dataformat import (
    DL0_SUBARRAY_TRIGGER_TABLE,
    DL0_TEL_POINTING_GROUP,
    DL0_TEL_TRIGGER_TABLE,
    DL1_SUBARRAY_POINTING_GROUP,
    DL1_SUBARRAY_TRIGGER_TABLE,
    DL1_TEL_CALIBRATION_GROUP,
    DL1_TEL_ILLUMINATOR_THROUGHPUT_GROUP,
    DL1_TEL_IMAGES_GROUP,
    DL1_TEL_MUON_GROUP,
    DL1_TEL_MUON_THROUGHPUT_GROUP,
    DL1_TEL_OPTICAL_PSF_GROUP,
    DL1_TEL_PARAMETERS_GROUP,
    DL1_TEL_POINTING_GROUP,
    DL1_TEL_TRIGGER_TABLE,
    DL2_SUBARRAY_GROUP,
    FIXED_POINTING_GROUP,
    R0_TEL_GROUP,
    R1_TEL_GROUP,
    SIMULATION_IMAGES_GROUP,
    SIMULATION_IMPACT_GROUP,
    SIMULATION_PARAMETERS_GROUP,
    SIMULATION_SHOWER_TABLE,
)
from ctapipe.io.metadata import (
    read_ctao_metadata,
    to_ctao_data_level,
    write_product_metadata_hdf5,
)
from ctapipe.monitoring.interpolation import PointingInterpolator
from dl1_data_handler.io.reader.base import (
    LST_EPOCH,
    DLDataReader,
    ProcessType,
)

from ctlearn import __version__ as ctlearn_version
from ctlearn import get_repository_url
from ctlearn.io.memory import (
    RamStagingDir,
    get_available_memory_bytes,
    get_shm_free_bytes,
    open_hdf5_input,
    open_hdf5_output,
    rewrite_provenance_urls,
)
from ctlearn.tools.utils import (
    FrameworkType,
    model_conv_backend,
    setup_framework,
    validate_conv_backend,
    validate_trait_dict,
)

# Convenient constants for column names and table keys
SUBARRAY_EVENT_KEYS = ["obs_id", "event_id"]
TEL_EVENT_KEYS = ["obs_id", "event_id", "tel_id"]
TEL_ITER_GROUPS = [
    R0_TEL_GROUP,
    R1_TEL_GROUP,
    FIXED_POINTING_GROUP,
    DL0_TEL_POINTING_GROUP,
    DL1_TEL_POINTING_GROUP,
    DL1_TEL_CALIBRATION_GROUP,
    DL1_TEL_ILLUMINATOR_THROUGHPUT_GROUP,
    DL1_TEL_MUON_THROUGHPUT_GROUP,
    DL1_TEL_OPTICAL_PSF_GROUP,
    DL1_TEL_PARAMETERS_GROUP,
    DL1_TEL_IMAGES_GROUP,
    DL1_TEL_MUON_GROUP,
    SIMULATION_IMAGES_GROUP,
    SIMULATION_IMPACT_GROUP,
    SIMULATION_PARAMETERS_GROUP,
]
DATALEVEL_TO_GROUP = {
    DataLevel.R0: R0_TEL_GROUP,
    DataLevel.R1: R1_TEL_GROUP,
    DataLevel.DL1_IMAGES: DL1_TEL_IMAGES_GROUP,
    DataLevel.DL1_PARAMETERS: DL1_TEL_PARAMETERS_GROUP,
    DataLevel.DL1_MUON: DL1_TEL_MUON_GROUP,
    DataLevel.DL2: DL2_SUBARRAY_GROUP,
}


class PredictCTLearnModel(Tool):
    """
    Base (abstract) tool to predict the gammaness, energy and arrival direction from R1/DL1 data using CTLearn models.

    This class handles the prediction of the gammaness, energy and arrival direction from pixel-wise image
    or waveform data. It also supports the extraction of the feature vectors from the backbone submodel to
    store them in the output file. The input data is loaded from the input url using the
    ``~dl1_data_handler.io.reader.base.DLDataReader`` and ``~ctlearn.io.keras.sequence.KerasSequence`` or
    ``~ctlearn.io.pytorch.dataset.PyTorchDataset``.
    The prediction is performed using the CTLearn models. The data is stored in the output file
    following the ctapipe DL2 data format. By default, waveforms and images are not copied to the DL2 output file
    unless explicitly enabled in the configuration. The ``start`` method is implemented in the subclasses to
    handle the prediction for mono and stereo mode.

    Attributes
    ----------
    input_url : pathlib.Path
        Input ctapipe HDF5 files including pixel-wise image or waveform data.
    dl1_features : bool
        Set whether to include the dl1 feature vectors in the output file.
    dl2_telescope : bool
        Set whether to include dl2 telescope-event-wise data in the output file.
    dl2_subarray : bool
        Set whether to include dl2 subarray-event-wise data in the output file.
    dl1dh_reader : dl1_data_handler.reader.DLDataReader
        DLDataReader object to read the data.
    dl1dh_reader_type : str
        Type of the DLDataReader to use for the prediction.
    stack_telescope_images : bool
        Set whether to stack the telescope images in the data loader. Requires ``stereo``.
    sort_by_intensity : bool
        Set whether to sort the telescope images by intensity in the data loader. Requires ``stereo``.
    prefix : str
        Name of the reconstruction algorithm used to generate the dl2 data.
    load_type_model_from : pathlib.Path
        Path to a Keras or PyTorch model file for the classification of the primary particle type.
    load_energy_model_from : pathlib.Path
        Path to a Keras or PyTorch model file for the regression of the primary particle energy.
    load_cameradirection_model_from : pathlib.Path
        Path to a Keras or PyTorch model file for the regression
        of the primary particle arrival direction based on camera coordinate offsets.
    load_skydirection_model_from : pathlib.Path
        Path to a Keras or PyTorch model file for the regression
        of the primary particle arrival direction based on spherical coordinate offsets.
    output_path : pathlib.Path
        Output path to save the dl2 prediction results.
    keras_verbose : int
        Verbosity mode of Keras during the prediction.
    strategy : tf.distribute.Strategy
        MirroredStrategy to distribute the prediction.
    data_loader : ctlearn.io.keras.sequence.KerasSequence
        KerasSequence object to load the data.
    indices : list of int
        List of indices for the data loaders.
    batch_size : int
        Size of the batch to perform inference of the neural network.
    last_batch_size : int
        Size of the last batch in the data loaders.

    Methods
    -------
    setup()
        Set up the tool.
    finish()
        Finish the tool.
    _predict_with_model(model_path)
        Load and predict with a CTLearn model.
    _predict_particletype(example_identifiers)
        Predict the classification of the primary particle type.
    _predict_energy(example_identifiers)
        Predict the energy of the primary particle.
    _predict_cameradirection(example_identifiers)
        Predict the arrival direction of the primary particle based on camera coordinate offsets.
    _predict_skydirection(example_identifiers)
        Predict the arrival direction of the primary particle based on spherical coordinate offsets.
    _transform_cam_coord_offsets_to_sky(table)
        Transform to camera coordinate offsets w.r.t. the telescope pointing to Alt/Az coordinates.
    _transform_spher_coord_offsets_to_sky(table)
        Transform to spherical coordinate offsets w.r.t. the telescope pointing to Alt/Az coordinates.
    _create_nan_table(nonexample_identifiers, columns, shapes, reco_task)
        Create a table with NaNs for missing predictions.
    _store_pointing(all_identifiers)
        Store the telescope pointing table from to the output file.
    _create_feature_vectors_table(example_identifiers, nonexample_identifiers, particletype_feature_vectors, energy_feature_vectors, direction_feature_vectors)
        Create the table for the DL1 feature vectors.
    """

    input_url = Path(
        help="Input ctapipe HDF5 files including pixel-wise image or waveform data",
        allow_none=True,
        exists=True,
        directory_ok=False,
        file_ok=True,
    ).tag(config=True)

    dl1_features = Bool(
        default_value=False,
        allow_none=False,
        help="Set whether to include the dl1 feature vectors in the output file.",
    ).tag(config=True)

    dl2_telescope = Bool(
        default_value=True,
        allow_none=False,
        help="Set whether to include dl2 telescope-event-wise data in the output file.",
    ).tag(config=True)

    dl2_subarray = Bool(
        default_value=True,
        allow_none=False,
        help="Set whether to include dl2 subarray-event-wise data in the output file.",
    ).tag(config=True)

    dl1dh_reader_type = ComponentName(DLDataReader, default_value="DLImageReader").tag(
        config=True
    )

    stack_telescope_images = Bool(
        default_value=False,
        allow_none=False,
        help=(
            "Set whether to stack the telescope images in the data loader. "
            "Requires DLDataReader mode to be ``stereo``."
        ),
    ).tag(config=True)

    sort_by_intensity = Bool(
        default_value=False,
        allow_none=False,
        help=(
            "Set whether to sort the telescope images by intensity in the data loader. "
            "Requires DLDataReader mode to be ``stereo``."
        ),
    ).tag(config=True)

    prefixes = Dict(
        default_value={
            "type": "CTLearnClassifier",
            "energy": "CTLearnRegressor",
            "cameradirection": "CTLearnCameraReconstructor",
            "skydirection": "CTLearnSkyReconstructor",
            "all": "CTLearn",
        },
        allow_none=False,
        help=(
            "Name of the reconstruction algorithm used "
            "to generate the dl2 data for each task."
        ),
    ).tag(config=True)

    load_type_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras or PyTorch model file for the classification of the primary particle type. "
            "Requires Keras/PyTorch consistency with other model paths."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    load_energy_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras or PyTorch model file for the regression of the primary particle energy. "
            "Requires Keras/PyTorch consistency with other model paths."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    load_cameradirection_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras or PyTorch model file for the reconstruction "
            "of the primary particle arrival direction based on camera coordinate offsets. "
            "Requires Keras/PyTorch consistency with other model paths."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    load_skydirection_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras or PyTorch model file for the reconstruction "
            "of the primary particle arrival direction based on spherical coordinate offsets. "
            "Requires Keras/PyTorch consistency with other model paths."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    batch_size = Int(
        default_value=64,
        allow_none=False,
        help="Size of the batch to perform inference of the neural network.",
    ).tag(config=True)

    num_workers = Int(
        default_value=0,
        allow_none=False,
        min=0,
        help="Number of worker processes to use for PyTorch data loading.",
    ).tag(config=True)

    output_path = Path(
        default_value="./output.dl2.h5",
        allow_none=False,
        help="Output path to save the dl2 prediction results",
    ).tag(config=True)

    load_in_memory = Bool(
        default_value=False,
        allow_none=False,
        help=(
            "Stage/load input and output HDF5 files in RAM (using /dev/shm when "
            "available, falling back to PyTables H5FD_CORE and disk I/O) to avoid "
            "repeated open/close and NFS seeks."
        ),
    ).tag(config=True)

    aliases = {
        ("i", "input_url"): "PredictCTLearnModel.input_url",
        ("t", "type_model"): "PredictCTLearnModel.load_type_model_from",
        ("e", "energy_model"): "PredictCTLearnModel.load_energy_model_from",
        (
            "d",
            "cameradirection_model",
        ): "PredictCTLearnModel.load_cameradirection_model_from",
        ("s", "skydirection_model"): "PredictCTLearnModel.load_skydirection_model_from",
        ("o", "output"): "PredictCTLearnModel.output_path",
    }

    flags = {
        **flag(
            "overwrite",
            "HDF5Merger.overwrite",
            "Overwrite the output file if it exists",
            "Do not overwrite the output file if it exists",
        ),
        **flag(
            "dl1-features",
            "PredictCTLearnModel.dl1_features",
            "Include dl1 features",
            "Exclude dl1 features",
        ),
        **flag(
            "dl2-telescope",
            "PredictCTLearnModel.dl2_telescope",
            "Include dl2 telescope-event-wise data in the output file",
            "Exclude dl2 telescope-event-wise data in the output file",
        ),
        **flag(
            "dl2-subarray",
            "PredictCTLearnModel.dl2_subarray",
            "Include dl2 subarray-event-wise data in the output file",
            "Exclude dl2 subarray-event-wise data in the output file",
        ),
        **flag(
            "r0-waveforms",
            "HDF5Merger.r0_waveforms",
            "Include r0 waveforms",
            "Exclude r0 waveforms",
        ),
        **flag(
            "r1-waveforms",
            "HDF5Merger.r1_waveforms",
            "Include r1 waveforms",
            "Exclude r1 waveforms",
        ),
        **flag(
            "dl1-parameters",
            "HDF5Merger.dl1_parameters",
            "Include dl1 parameters",
            "Exclude dl1 parameters",
        ),
        **flag(
            "dl1-images",
            "HDF5Merger.dl1_images",
            "Include dl1 images",
            "Exclude dl1 images",
        ),
        **flag(
            "true-parameters",
            "HDF5Merger.true_parameters",
            "Include true parameters",
            "Exclude true parameters",
        ),
        **flag(
            "true-images",
            "HDF5Merger.true_images",
            "Include true images",
            "Exclude true images",
        ),
        **flag(
            "load-in-memory",
            "PredictCTLearnModel.load_in_memory",
            "Load/stage HDF5 files in RAM",
            "Use standard disk-backed HDF5 I/O",
        ),
    }

    classes = classes_with_traits(DLDataReader)

    @property
    def _effective_input_url(self):
        """Return staged input path when active, else ``self.input_url``."""
        staged = getattr(self, "_staged_input_url", None)
        return staged if staged is not None else self.input_url

    @property
    def _effective_output_path(self):
        """Return staged output path when active, else ``self.output_path``."""
        staged = getattr(self, "_staged_output_path", None)
        return staged if staged is not None else self.output_path

    @property
    def _output_target(self):
        """Return persistent open output PyTables handle if available, else path."""
        h5 = getattr(self, "_output_h5", None)
        if h5 is not None and getattr(h5, "isopen", False):
            return h5
        return self._effective_output_path

    def _cleanup_ram_io(self, *, commit_output: bool = False) -> None:
        """Close open prediction HDF5 handles, commit staged output, and clean RAM."""
        out_h5 = getattr(self, "_output_h5", None)
        self._output_h5 = None
        in_h5 = getattr(self, "_input_h5", None)
        self._input_h5 = None
        staging = getattr(self, "_ram_staging", None)
        staged_out = getattr(self, "_staged_output_path", None)
        staged_in = getattr(self, "_staged_input_url", None)
        try:
            if out_h5 is not None and getattr(out_h5, "isopen", False):
                out_h5.close()
        finally:
            try:
                if in_h5 is not None and getattr(in_h5, "isopen", False):
                    in_h5.close()
            finally:
                if staging is not None:
                    reader = getattr(self, "dl1dh_reader", None)
                    close_files = getattr(reader, "close_files", None)
                    if callable(close_files) and staged_in is not None:
                        close_files()
                    self._staged_input_url = None
                    self._staged_output_path = None
                    self._ram_staging = None
                    try:
                        if (
                            commit_output
                            and staged_out is not None
                            and staged_out.exists()
                        ):
                            staging.commit_output(staged_out, self.output_path)
                            rewrite_provenance_urls(
                                {str(staged_out): str(self.output_path)}
                            )
                    finally:
                        staging.cleanup()

    def _validate_merger_output_policy(self) -> tuple[bool, bool]:
        """Validate ``output_path`` against ``HDF5Merger`` overwrite/append rules."""
        merger_cfg = self.config.get("HDF5Merger", {})
        merger_overwrite = bool(merger_cfg.get("overwrite", False))
        merger_append = bool(merger_cfg.get("append", False))
        if merger_overwrite and merger_append:
            raise TraitError("overwrite and append are mutually exclusive")
        output_exists = self.output_path.exists()
        if merger_append and not output_exists:
            raise TraitError(
                f"Cannot append to '{self.output_path}': file does not exist"
            )
        if output_exists and not (merger_append or merger_overwrite):
            raise TraitError(
                f"output_path '{self.output_path}' exists but neither append "
                "nor overwrite allowed"
            )
        return merger_overwrite, merger_append

    def setup(self):
        """
        Initialize the tool configuration, validate parameters, and setup data handlers.

        This method is the first part of the tool execution lifecycle. It validates input arguments,
        sets up the configuration dictionary, configures the output file, and prepares the DataReader
        to ensure everything is ready before the core processing begins.
        """
        self.activity_start_time = Time.now()
        self.log.info("ctlearn version %s", ctlearn_version)
        # Validate the prefixes trait dictionary
        validate_trait_dict(
            self.prefixes, ["type", "energy", "cameradirection", "skydirection", "all"]
        )
        # Set default HDF5Merger options (disable waveform/image copying by default for standard DL2 output)
        self.log.info(
            "HDF5Merger: waveforms and images will not be copied to the DL2 output by default; "
            "set 'r0_waveforms', 'r1_waveforms', 'dl1_images' and/or 'true_images' to true in the "
            "configuration to enable waveform and/or image copying."
        )
        for merger_default in [
            "r0_waveforms",
            "r1_waveforms",
            "dl1_images",
            "true_images",
        ]:
            self.config.setdefault("HDF5Merger", {}).setdefault(merger_default, False)
        self._staged_input_url = None
        self._staged_output_path = None
        self._input_h5 = None
        self._output_h5 = None
        self._ram_staging = None
        self._output_in_memory = False
        self._exit_stack.callback(self._cleanup_ram_io, commit_output=False)
        try:
            in_mem_active = False
            # Copy selected tables from the input file to the output file
            self.log.info("Copying to output destination.")
            if self.load_in_memory and self.input_url.exists():
                _, merger_append = self._validate_merger_output_policy()
                in_size = self.input_url.stat().st_size
                shm_free = get_shm_free_bytes()
                avail_ram = get_available_memory_bytes()
                limit_bytes = (
                    None
                    if shm_free is None
                    else (
                        shm_free * 0.85
                        if avail_ram is None
                        else min(shm_free * 0.85, avail_ram * 0.75)
                    )
                )
                if (
                    not merger_append
                    and limit_bytes is not None
                    and in_size * 2.5 <= limit_bytes
                ):
                    self._ram_staging = RamStagingDir()
                    self._staged_input_url = self._ram_staging.stage_file(
                        self.input_url, subdir="input"
                    )
                    self._staged_output_path = (
                        self._ram_staging.root / self.output_path.name
                    )
                    self.log.info(
                        "Staged input HDF5 '%s' in RAM ('%s', %.1f MiB)",
                        self.input_url,
                        self._ram_staging.root,
                        in_size / (1024**2),
                    )
                    with HDF5Merger(
                        self._effective_output_path,
                        dl2_subarray=False,
                        dl2_telescope=False,
                        parent=self,
                    ) as merger:
                        merger(self._effective_input_url)
                    rewrite_provenance_urls(
                        {
                            str(self._effective_input_url): str(self.input_url),
                            str(self._effective_output_path): str(self.output_path),
                        }
                    )
                else:
                    self._input_h5, in_mem_active = open_hdf5_input(
                        self.input_url,
                        load_in_memory=True,
                        logger=self.log,
                    )
                    with HDF5Merger(
                        self.output_path,
                        dl2_subarray=False,
                        dl2_telescope=False,
                        parent=self,
                    ) as merger:
                        merger(self._input_h5)
                    self._input_h5.close()
                    self._input_h5 = None
            else:
                with HDF5Merger(
                    self.output_path,
                    dl2_subarray=False,
                    dl2_telescope=False,
                    parent=self,
                ) as merger:
                    merger(self.input_url)
            # Collect all configured model path attributes
            model_paths = [
                self.load_type_model_from,
                self.load_energy_model_from,
                self.load_cameradirection_model_from,
                self.load_skydirection_model_from,
            ]
            # Reads the model paths and set up the Keras or PyTorch framework
            self.framework_type, self.num_devices, self.strategy, self.device = (
                setup_framework(model_paths)
            )
            self.log.info("Framework selected: %s", self.framework_type.value)
            if self.framework_type == FrameworkType.KERAS:
                atexit.register(
                    self.strategy._extended._collective_ops._lock.locked  # type: ignore
                )
                self.log.info(
                    "Using Keras MirroredStrategy with %d replica(s).", self.num_devices
                )
            elif self.framework_type == FrameworkType.PYTORCH:
                import torch

                if self.device == torch.device("cpu"):
                    self.log.info("Using PyTorch CPU device.")
                else:
                    self.log.info(
                        "Using PyTorch GPU device(s). Count: %d", self.num_devices
                    )
            # Set up the data reader
            self.log.info("Loading data reader:")
            self.log.info("For a large dataset, this may take a while...")
            self.dl1dh_reader = DLDataReader.from_name(
                self.dl1dh_reader_type,
                input_url_signal=[self._effective_input_url],
                parent=self,
            )
            if (
                self.load_in_memory
                and self._ram_staging is None
                and in_mem_active
                and self.num_workers == 0
            ):
                for fn, fh in list(self.dl1dh_reader.files.items()):
                    new_h5, reopened = open_hdf5_input(
                        fn, load_in_memory=True, logger=self.log
                    )
                    if reopened:
                        fh.close()
                        self.dl1dh_reader.files[fn] = new_h5
                    else:
                        new_h5.close()
            if (
                int(
                    self.dl1dh_reader.data_format_version.split(".")[0].replace("v", "")
                )
                >= 8
            ):
                self.subarray_trigger_table_path = DL0_SUBARRAY_TRIGGER_TABLE
                self.tel_trigger_table_path = DL0_TEL_TRIGGER_TABLE
            else:
                self.subarray_trigger_table_path = DL1_SUBARRAY_TRIGGER_TABLE
                self.tel_trigger_table_path = DL1_TEL_TRIGGER_TABLE
            self.log.info(
                "Number of events loaded: %s", self.dl1dh_reader.get_n_events()
            )
            # Check if the number of events is enough to form a batch
            if self.dl1dh_reader.get_n_events() < self.batch_size:
                raise ToolConfigurationError(
                    f"{self.dl1dh_reader.get_n_events()} events are not enough "
                    f"to form a batch of size {self.batch_size}. Reduce the batch size."
                )
            # Set the indices for the data loaders
            self.indices = list(range(self.dl1dh_reader.get_n_events()))
            self.last_batch_size = len(self.indices) % (
                self.batch_size * self.num_devices
            )
            self._output_h5, self._output_in_memory = open_hdf5_output(
                self._effective_output_path,
                mode="r+",
                load_in_memory=(self.load_in_memory and self._ram_staging is None),
                logger=self.log,
            )
            # Ensure subarray consistency in the output file
            self._ensure_subarray_consistency()
        except Exception:
            self._cleanup_ram_io(commit_output=False)
            raise

    def finish(self):
        """
        Perform final cleanup and save metadata after the core logic completes.

        This method writes provenance data (such as configuration and execution context)
        to the output file, finalizes tables, and ensures all file handlers are safely closed.
        """
        # Overwrite CTAO reference metadata to the output file
        self._overwrite_meta()
        self._cleanup_ram_io(commit_output=True)
        self.log.info("Tool is shutting down")

    def _overwrite_meta(self):
        """Overwrite CTAO metadata in the output file."""
        out_h5 = getattr(self, "_output_h5", None)
        if out_h5 is not None and getattr(out_h5, "isopen", False):
            ctao_metadata = read_ctao_metadata(out_h5)
            h5_ctx = nullcontext(out_h5)
        else:
            target_path = self._effective_output_path
            ctao_metadata = read_ctao_metadata(target_path)
            h5_ctx = tables.open_file(target_path, mode="r+")
        with h5_ctx as h5_file:
            # Update CTA Activity metadata
            ctao_metadata.activity.id = uuid.uuid4()
            ctao_metadata.activity.name = self.name
            ctao_metadata.activity.software = Software(
                name="ctlearn",
                version=ctlearn_version,
                url=get_repository_url(),
            )
            ctao_metadata.activity.start = self.activity_start_time
            ctao_metadata.activity.end = Time.now()
            # Update CTA Product metadata
            ctao_metadata.data.level = to_ctao_data_level(
                self._get_data_levels(h5_file)
            )
            ctao_metadata.creation_time = self.activity_start_time
            ctao_metadata.instance.id = uuid.uuid4()
            write_product_metadata_hdf5(
                product=ctao_metadata,
                h5file=h5_file,
                remove_legacy=True,
            )

    def _get_data_levels(self, h5file) -> list[DataLevel]:
        """Get the data levels present in the HDF5 file."""
        data_levels = sorted(
            (
                level
                for level, group in DATALEVEL_TO_GROUP.items()
                if hasattr(h5file.root, group)
            ),
            key=lambda level: level.value,
        )
        if not data_levels:
            raise ValueError(f"No data levels found in output file {self.output_path}")
        return data_levels

    def _ensure_subarray_consistency(self):
        """
        Align subarray metadata and trigger tables with the selected telescopes.

        When only a subset of telescopes is processed, overwrite the output file's
        SubarrayDescription and trim the DL1 trigger tables to keep events that
        involve the selected telescopes. Also rebuild the subarray trigger table
        with the corresponding telescope participation masks.
        """

        input_subarray = SubarrayDescription.from_hdf(
            self._effective_input_url,
            focal_length_choice=self.dl1dh_reader.focal_length_choice,
        )
        if SubarrayDescription.check_matching_subarrays(
            [input_subarray, self.dl1dh_reader.subarray]
        ):
            return

        # From the merger tool a SubarrayDescription for the full array is already stored
        # in the output file. We need to remove it to avoid conflicts when storing
        # the new SubarrayDescription for the selected telescopes.
        out_h5 = getattr(self, "_output_h5", None)
        if out_h5 is not None and getattr(out_h5, "isopen", False):
            out_h5.remove_node("/configuration/instrument", recursive=True)
        else:
            with tables.open_file(self._effective_output_path, mode="a") as h5file:
                h5file.remove_node("/configuration/instrument", recursive=True)
        selected_subarray = input_subarray.select_subarray(
            set(self.dl1dh_reader.tel_ids)
        )
        selected_subarray.to_hdf(self._output_target)
        self.log.info("SubarrayDescription was stored in '%s'", self.output_path)
        tel_trigger_table = read_table(
            self._output_target,
            self.tel_trigger_table_path,
        )
        mask = np.isin(tel_trigger_table["tel_id"], self.dl1dh_reader.tel_ids)
        tel_trigger_table = tel_trigger_table[mask]
        tel_trigger_table.sort(TEL_EVENT_KEYS)

        write_table(
            tel_trigger_table,
            self._output_target,
            self.tel_trigger_table_path,
            overwrite=True,
        )

        subarray_trigger_table = tel_trigger_table.copy()
        subarray_columns = SUBARRAY_EVENT_KEYS + ["time"]
        # In older data formats the event type is not included in the trigger table, so we need to
        # check if it is present before keeping the column to be backwards compatible.
        if "event_type" in subarray_trigger_table.colnames:
            subarray_columns.append("event_type")
        subarray_trigger_table.keep_columns(subarray_columns)
        subarray_trigger_table = unique(
            subarray_trigger_table, keys=SUBARRAY_EVENT_KEYS
        )

        tel_trigger_groups = tel_trigger_table.group_by(SUBARRAY_EVENT_KEYS)
        tel_with_trigger = []
        for tel_trigger in tel_trigger_groups.groups:
            tel_with_trigger_mask = np.zeros(len(self.dl1dh_reader.tel_ids), dtype=bool)
            tel_with_trigger_mask[
                self.dl1dh_reader.subarray.tel_ids_to_indices(tel_trigger["tel_id"])
            ] = True
            tel_with_trigger.append(tel_with_trigger_mask)

        subarray_trigger_table.add_column(
            tel_with_trigger, index=-2, name="tels_with_trigger"
        )

        write_table(
            subarray_trigger_table,
            self._output_target,
            self.subarray_trigger_table_path,
            overwrite=True,
        )
        # Update the simulation shower table to keep only events present in the subarray trigger table
        if self.dl1dh_reader.process_type == ProcessType.Simulation:
            subarray_trigger_table.keep_columns(SUBARRAY_EVENT_KEYS)
            sim_shower_table = read_table(
                self._output_target,
                SIMULATION_SHOWER_TABLE,
            )
            sim_shower_table = join(
                sim_shower_table,
                subarray_trigger_table,
                keys=SUBARRAY_EVENT_KEYS,
                join_type="right",
            )
            sim_shower_table.sort(SUBARRAY_EVENT_KEYS)
            write_table(
                sim_shower_table,
                self._output_target,
                SIMULATION_SHOWER_TABLE,
                overwrite=True,
            )
        # Delete telescope-specific tables for unselected telescopes
        self._delete_unselected_telescope_tables()

    def _delete_unselected_telescope_tables(self):
        """
        Delete telescope-specific tables for unselected telescopes from the output file.

        Iterates through all telescope-related groups in the HDF5 file and removes
        tables corresponding to telescopes that are not in the selected telescope list.
        This ensures the output file only contains data for the telescopes that were
        processed. The camera configuration tables are also pruned based on the camera indices.
        """
        # Open the HDF5 file to prune the unselected telescope tables and camera configurations
        out_h5 = getattr(self, "_output_h5", None)
        h5_ctx = (
            nullcontext(out_h5)
            if out_h5 is not None and getattr(out_h5, "isopen", False)
            else tables.open_file(self._effective_output_path, mode="r+")
        )
        with h5_ctx as h5_file:

            def prune_group(group, valid_ids):
                """
                Prune unnecessary tables from the HDF5 group to save space and clean up predictions.
                """
                for table in group._f_iter_nodes("Table"):
                    idx = int(table._v_name.split("_")[-1])
                    if idx not in valid_ids:
                        table._f_remove()

            # Telescope-specific tables
            tel_ids = set(self.dl1dh_reader.tel_ids)
            for group_name in TEL_ITER_GROUPS:
                group = getattr(h5_file.root, group_name, None)
                if group is not None:
                    prune_group(group, tel_ids)

    def _create_nan_table(self, nonexample_identifiers, columns, shapes, reco_task):
        """
        Create a table with NaNs for missing predictions.

        This method creates a table with NaNs for missing predictions for the non-example identifiers.
        In stereo mode, the table also a column for the valid telescopes is added with all False values.

        Parameters:
        -----------
        nonexample_identifiers : astropy.table.Table
            Table containing the non-example identifiers.
        columns : list of str
            List of column names to create in the table.
        shapes : list of shapes
            List of shapes for the columns to create in the table.
        reco_task : str
            Reconstruction task name.

        Returns:
        --------
        nan_table : astropy.table.Table
            Table containing NaNs for missing predictions.
        """
        # Create a table with NaNs for missing predictions
        nan_table = nonexample_identifiers.copy()
        for column_name, shape in zip(columns, shapes):
            nan_table.add_column(np.full(shape, np.nan), name=column_name)
        # Add that no telescope is valid for the non-example identifiers in stereo mode
        if self.dl1dh_reader.mode == "stereo":
            nan_table.add_column(
                np.zeros(
                    (len(nonexample_identifiers), len(self.dl1dh_reader.tel_ids)),
                    dtype=bool,
                ),
                name=f"{self.prefixes[reco_task]}_telescopes",
            )
        return nan_table

    def deduplicate_first_valid(
        self,
        table: Table,
        keys=("obs_id", "event_id"),
        valid_col="CTLearn_is_valid",
    ):
        """
        Return a deduplicated Astropy Table.

        For each group defined by `keys`, keep the first row where
        `valid_col` is True. If none are valid, keep the first row.

        Parameters
        ----------
        table : astropy.table.Table
            The table to deduplicate.
        keys : tuple or list of str, optional
            Column names defining groups for deduplication. Default is ("obs_id", "event_id").
        valid_col : str, optional
            Column name indicating row validity. Default is "CTLearn_is_valid".

        Returns
        -------
        deduplicated_table : astropy.table.Table
            Deduplicated table containing first valid entry per group.
        """

        t = table.copy()

        t.sort(list(keys) + [valid_col], reverse=[False] * len(keys) + [True])

        return unique(t, keys=list(keys), keep="first")

    def _predict_models_single_pass(self, model_paths_by_task):
        """Load active models and predict all requested tasks in one data pass.

        Parameters
        ----------
        model_paths_by_task : dict of str -> pathlib.Path
            Mapping from task key (e.g., ``'type'``, ``'energy'``,
            ``'cameradirection'``, ``'skydirection'``) to model file path.

        Returns
        -------
        dict of str -> tuple of (astropy.table.Table, np.ndarray or None)
            Predictions table and optional feature vectors per task key.
        """
        if not model_paths_by_task:
            return {}
        if self.framework_type == FrameworkType.KERAS:
            return self._predict_with_keras_models(model_paths_by_task)
        if self.framework_type == FrameworkType.PYTORCH:
            return self._predict_with_pytorch_models(model_paths_by_task)
        raise ValueError(f"Unsupported framework type: {self.framework_type}")

    def _predict_with_model(self, model_path):
        """Select the framework to load and predict the data."""
        return self._predict_models_single_pass({"_single": model_path})["_single"]

    def _predict_with_keras_models(self, model_paths_by_task):
        """Load and predict one or more Keras models in a single dataset pass."""
        import keras

        from ctlearn.io.keras.sequence import KerasSequence

        data_loader = KerasSequence(
            self.dl1dh_reader,
            self.indices,
            tasks=[],
            batch_size=self.batch_size * self.num_devices,
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )
        # KerasSequence truncates trailing incomplete batches; build a tail loader
        # so every event receives a prediction.
        data_loader_last_batch = None
        if self.last_batch_size > 0:
            last_batch_indices = self.indices[-self.last_batch_size :]
            data_loader_last_batch = KerasSequence(
                self.dl1dh_reader,
                last_batch_indices,
                tasks=[],
                batch_size=self.last_batch_size,
                sort_by_intensity=self.sort_by_intensity,
                stack_telescope_images=self.stack_telescope_images,
            )

        def _raise_on_shape_mismatch(err):
            if str(err).startswith("Input 0 of layer"):
                raise ToolConfigurationError(
                    "Model input shape does not match the prediction data. "
                    "This is usually caused by selecting the wrong telescope_id. "
                    "Please ensure the telescope configuration matches the one used "
                    "for training."
                ) from err
            raise err

        scope_ctx = (
            self.strategy.scope()
            if getattr(self, "strategy", None) is not None
            else nullcontext()
        )
        with scope_ctx:
            loaded_specs = {}
            for req_task, model_path in model_paths_by_task.items():
                model = keras.saving.load_model(model_path)
                validate_conv_backend(
                    self.dl1dh_reader.image_mappers, model_conv_backend(model)
                )
                prediction_colname = (
                    "type"
                    if isinstance(model.layers[-1], keras.layers.Softmax)
                    else model.layers[-1].name
                )
                if self.dl1_features:
                    backbone_model = model.get_layer(index=1)
                    backbone_output_shape = keras.Input(model.layers[2].input.shape[1:])
                    x = backbone_output_shape
                    for layer in model.layers[2:]:
                        x = layer(x)
                    head = keras.Model(inputs=backbone_output_shape, outputs=x)
                    loaded_specs[req_task] = (
                        prediction_colname,
                        backbone_model,
                        head,
                        model,
                    )
                else:
                    loaded_specs[req_task] = (prediction_colname, None, None, model)

            # Preserve distributed Keras predict() when running a single model across
            # multiple replicas.
            if len(loaded_specs) == 1 and self.num_devices > 1:
                req_task, (prediction_colname, backbone_model, head, model) = next(
                    iter(loaded_specs.items())
                )
                feature_vectors = None
                predict_data = None
                if self.dl1_features:
                    if len(data_loader) > 0:
                        try:
                            feature_vectors = backbone_model.predict(data_loader)
                        except ValueError as err:
                            _raise_on_shape_mismatch(err)
                        predict_data = Table(
                            {prediction_colname: head.predict(feature_vectors)}
                        )
                    if data_loader_last_batch is not None:
                        try:
                            fvs_last = backbone_model.predict(data_loader_last_batch)
                        except ValueError as err:
                            _raise_on_shape_mismatch(err)
                        last_tbl = Table({prediction_colname: head.predict(fvs_last)})
                        if feature_vectors is None:
                            feature_vectors = fvs_last
                            predict_data = last_tbl
                        else:
                            feature_vectors = np.concatenate(
                                (feature_vectors, fvs_last)
                            )
                            predict_data = vstack([predict_data, last_tbl])
                else:
                    if len(data_loader) > 0:
                        try:
                            raw_preds = model.predict(data_loader)
                        except ValueError as err:
                            _raise_on_shape_mismatch(err)
                        predict_data = (
                            Table({prediction_colname: raw_preds})
                            if prediction_colname == "type"
                            else Table(raw_preds)
                        )
                    if data_loader_last_batch is not None:
                        try:
                            raw_last = model.predict(data_loader_last_batch)
                        except ValueError as err:
                            _raise_on_shape_mismatch(err)
                        last_tbl = (
                            Table({prediction_colname: raw_last})
                            if prediction_colname == "type"
                            else Table(raw_last)
                        )
                        predict_data = (
                            last_tbl
                            if predict_data is None
                            else vstack([predict_data, last_tbl])
                        )
                return {req_task: (predict_data, feature_vectors)}

            preds_lists = {req_task: [] for req_task in loaded_specs}
            fvs_lists = {req_task: [] for req_task in loaded_specs}

            for loader in (data_loader, data_loader_last_batch):
                if loader is None:
                    continue
                for batch_idx in range(len(loader)):
                    x_batch, _ = loader[batch_idx]
                    for req_task, (
                        prediction_colname,
                        backbone_model,
                        head,
                        model,
                    ) in loaded_specs.items():
                        if self.dl1_features:
                            try:
                                fvs = np.asarray(
                                    backbone_model.predict_on_batch(x_batch)
                                )
                            except ValueError as err:
                                _raise_on_shape_mismatch(err)
                            preds = head.predict_on_batch(fvs)
                            fvs_lists[req_task].append(fvs)
                        else:
                            try:
                                preds = model.predict_on_batch(x_batch)
                            except ValueError as err:
                                _raise_on_shape_mismatch(err)
                        if isinstance(preds, dict):
                            preds = preds.get(
                                prediction_colname, next(iter(preds.values()))
                            )
                        preds_lists[req_task].append(np.asarray(preds))

        results = {}
        for req_task, (prediction_colname, _, _, _) in loaded_specs.items():
            if not preds_lists[req_task]:
                results[req_task] = (Table(), None)
                continue
            all_preds = np.concatenate(preds_lists[req_task], axis=0)
            predict_data = Table({prediction_colname: all_preds})
            feature_vectors = (
                np.concatenate(fvs_lists[req_task], axis=0)
                if self.dl1_features and fvs_lists[req_task]
                else None
            )
            results[req_task] = (predict_data, feature_vectors)
        return results

    def _predict_with_keras_model(self, model_path):
        """
        Load and predict with a CTLearn Keras-based model.

        Load a model from the specified path and predict the data using the loaded model.
        If a last batch loader is provided, predict the last batch and stack the results.

        Parameters
        ----------
        model_path : str
            Path to a Keras model file (Keras3).

        Returns
        -------
        predict_data : astropy.table.Table
            Table containing the prediction results.
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        return self._predict_with_keras_models({"_single": model_path})["_single"]

    def _predict_with_pytorch_models(self, model_paths_by_task):
        """Load and predict one or more PyTorch models in a single dataset pass."""
        import torch
        from torch import nn
        from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

        from ctlearn.io.pytorch.dataset import PyTorchDataset

        loaded_models = {}
        for req_task, model_path in model_paths_by_task.items():
            model = torch.load(model_path, map_location=self.device, weights_only=False)

            if isinstance(model, dict) and "model" in model:
                saved_config = model.get("ctlearn_config", {})
                current_config = dict(self.config) if self.config else {}

                if "DLDataReader" in saved_config and "DLDataReader" in current_config:
                    for key, saved_val in saved_config["DLDataReader"].items():
                        current_val = current_config["DLDataReader"].get(key)
                        if current_val is not None and current_val != saved_val:
                            raise ValueError(
                                f"Configuration mismatch: The model was trained with DLDataReader.{key}={saved_val}, "
                                f"but you are trying to predict with {key}={current_val}. "
                                "Adjust the prediction configuration to match."
                            )
                model = model["model"]

            if not isinstance(model, nn.Module):
                raise TypeError(
                    f"Expected a PyTorch 'nn.Module' object at '{model_path}', "
                    f"but got '{type(model).__name__}'. "
                    "Ensure the model was saved via 'torch.save(model, path)' rather than 'torch.save(model.state_dict(), path)'."
                )
            validate_conv_backend(
                self.dl1dh_reader.image_mappers, model_conv_backend(model)
            )
            model.eval()
            fallback_task_name = (
                next(iter(model.head.heads_dict.keys()))
                if hasattr(model, "head") and hasattr(model.head, "heads_dict")
                else req_task
            )
            if self.num_devices > 1:
                model = nn.DataParallel(model)
            loaded_models[req_task] = (model, fallback_task_name)

        dataset = PyTorchDataset(
            self.dl1dh_reader,
            self.indices,
            tasks=[],
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )
        dataloader_kwargs = {
            "batch_size": None,
            "num_workers": self.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if self.num_workers > 0:
            dataloader_kwargs["multiprocessing_context"] = "fork"
        data_loader = DataLoader(
            dataset,
            sampler=BatchSampler(
                SequentialSampler(dataset),
                batch_size=self.batch_size * self.num_devices,
                drop_last=False,
            ),
            **dataloader_kwargs,
        )

        predictions_by_task = {req_task: {} for req_task in loaded_models}
        feature_vectors_by_task = {req_task: [] for req_task in loaded_models}

        with torch.inference_mode():
            for batch in data_loader:
                inputs = batch[0]
                if self.device.type != "cpu":
                    if inputs.ndim == 4:
                        inputs = inputs.to(
                            self.device,
                            memory_format=torch.contiguous_format,
                            non_blocking=True,
                        )
                    else:
                        inputs = inputs.contiguous().to(self.device, non_blocking=True)
                elif inputs.ndim == 4 and not inputs.is_contiguous():
                    inputs = inputs.contiguous()

                for req_task, (model, fallback_task_name) in loaded_models.items():
                    model_out = model(inputs)
                    if isinstance(model_out, tuple) and len(model_out) == 2:
                        predictions, features = model_out
                    else:
                        predictions, features = model_out, None
                    if self.dl1_features and features is not None:
                        feature_vectors_by_task[req_task].append(features.cpu().numpy())
                    if isinstance(predictions, torch.Tensor):
                        predictions_by_task[req_task].setdefault(
                            fallback_task_name, []
                        ).append(predictions.cpu().numpy())
                    elif isinstance(predictions, dict):
                        for task_name, output_tensor in predictions.items():
                            predictions_by_task[req_task].setdefault(
                                task_name, []
                            ).append(output_tensor.cpu().numpy())

        results = {}
        for req_task in loaded_models:
            predict_data = Table(
                {
                    task_name: np.concatenate(batches, axis=0)
                    for task_name, batches in predictions_by_task[req_task].items()
                }
            )
            fv_list = feature_vectors_by_task[req_task]
            feature_vectors = (
                np.concatenate(fv_list, axis=0)
                if self.dl1_features and fv_list
                else None
            )
            results[req_task] = (predict_data, feature_vectors)
        return results

    def _predict_with_pytorch_model(self, model_path):
        """
        Load and predict with a CTLearn PyTorch-based model.

        Parameters
        ----------
        model_path : str
            Path to a PyTorch model checkpoint/file.

        Returns
        -------
        predict_data : astropy.table.Table
            Table containing the prediction results.
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        return self._predict_with_pytorch_models({"_single": model_path})["_single"]

    def _format_particletype_prediction(
        self, example_identifiers, predict_data, feature_vectors
    ):
        """Format raw classification model output into a DL2 particle-type table."""
        particletype_table = example_identifiers.copy()
        preds = predict_data["type"]
        if self.framework_type == FrameworkType.PYTORCH:
            from scipy.special import softmax

            preds = softmax(preds, axis=1)
        particletype_table.add_column(
            preds.T[1], name=f"{self.prefixes['type']}_tel_prediction"
        )
        return particletype_table, feature_vectors

    def _format_energy_prediction(
        self, example_identifiers, predict_data, feature_vectors
    ):
        """Format raw energy model output into a DL2 energy table."""
        reco_energy = u.Quantity(
            np.power(
                10, np.asarray(predict_data["energy"], dtype=np.float32).reshape(-1)
            ),
            unit=u.TeV,
        )
        energy_table = example_identifiers.copy()
        energy_table.add_column(
            reco_energy, name=f"{self.prefixes['energy']}_tel_energy"
        )
        return energy_table, feature_vectors

    def _format_cameradirection_prediction(
        self, example_identifiers, predict_data, feature_vectors
    ):
        """Format raw camera-direction output into a DL2 camera-offset table."""
        cam_coord_offset_x = u.Quantity(predict_data["cameradirection"].T[0], unit=u.m)
        cam_coord_offset_y = u.Quantity(predict_data["cameradirection"].T[1], unit=u.m)
        cameradirection_table = example_identifiers.copy()
        cameradirection_table.add_column(cam_coord_offset_x, name="cam_coord_offset_x")
        cameradirection_table.add_column(cam_coord_offset_y, name="cam_coord_offset_y")
        return cameradirection_table, feature_vectors

    def _format_skydirection_prediction(
        self, example_identifiers, predict_data, feature_vectors
    ):
        """Format raw sky-direction output into a DL2 nominal-offset table."""
        fov_lon = u.Quantity(predict_data["skydirection"].T[0], unit=u.deg)
        fov_lat = u.Quantity(predict_data["skydirection"].T[1], unit=u.deg)
        skydirection_table = example_identifiers.copy()
        skydirection_table.add_column(fov_lon, name="fov_lon")
        skydirection_table.add_column(fov_lat, name="fov_lat")
        return skydirection_table, feature_vectors

    def _predict_particletype(self, example_identifiers):
        """
        Predict the classification of the primary particle type.

        This method uses a pre-trained type model to predict the type of the primary particle
        for a given set of example identifiers. The predicted classification score ('gammaness')
        is added to the example identifiers table.

        Parameters:
        -----------
        particletype_table : astropy.table.Table
            Table containing the example identifiers with an additional column for the
            predicted classification score ('gammaness').
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        self.log.info(
            "Predicting for the classification of the primary particle type..."
        )
        predict_data, feature_vectors = self._predict_with_model(
            self.load_type_model_from
        )
        return self._format_particletype_prediction(
            example_identifiers, predict_data, feature_vectors
        )

    def _predict_energy(self, example_identifiers):
        """
        Predict the energy of the primary particle.

        This method uses a pre-trained energy model to predict the energy of the primary particle
        for a given set of example identifiers. The predicted energy is then converted from
        log10(TeV) to TeV and added to the example identifiers table.

        Parameters:
        -----------
        energy_table : astropy.table.Table
            Table containing the example identifiers with an additional column for the
            reconstructed energy in TeV.
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        self.log.info("Predicting for the regression of the primary particle energy...")
        predict_data, feature_vectors = self._predict_with_model(
            self.load_energy_model_from
        )
        return self._format_energy_prediction(
            example_identifiers, predict_data, feature_vectors
        )

    def _predict_cameradirection(self, example_identifiers):
        """
        Predict the arrival direction of the primary particle based on camera coordinate offsets.

        This method uses a pre-trained direction model to predict the arrival direction of the
        primary particle for a given set of example identifiers. The predicted camera coordinate offsets
        is added to the example identifiers table.

        Parameters:
        -----------
        example_identifiers : astropy.table.Table
            Table containing the example identifiers.

        Returns:
        --------
        cameradirection_table : astropy.table.Table
            Table containing the example identifiers with an additional column for the
            reconstructed camera coordinate offsets in x and y.
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        self.log.info(
            "Predicting for the reconstruction of the primary particle arrival direction based on camera coordinate offsets..."
        )
        predict_data, feature_vectors = self._predict_with_model(
            self.load_cameradirection_model_from
        )
        return self._format_cameradirection_prediction(
            example_identifiers, predict_data, feature_vectors
        )

    def _predict_skydirection(self, example_identifiers):
        """
        Predict the arrival direction of the primary particle based on spherical coordinate offsets.

        This method uses a pre-trained direction model to predict the arrival direction of the primary
        particle for a given set of example identifiers. The predicted spherical coordinate offsets is
        added to the example identifiers table.

        Parameters:
        -----------
        example_identifiers : astropy.table.Table
            Table containing the example identifiers.

        Returns:
        --------
        skydirection_table : astropy.table.Table
            Table containing the example identifiers with an additional column for the
            reconstructed spherical coordinate offsets in fov_lon and fov_lat.
        feature_vectors : np.ndarray
            Feature vectors extracted from the backbone model.
        """
        self.log.info(
            "Predicting for the reconstruction of the primary particle arrival direction based on spherical coordinate offsets..."
        )
        predict_data, feature_vectors = self._predict_with_model(
            self.load_skydirection_model_from
        )
        return self._format_skydirection_prediction(
            example_identifiers, predict_data, feature_vectors
        )

    def _transform_cam_coord_offsets_to_sky(self, table) -> Table:
        """
        Transform the predicted camera coordinate offsets w.r.t. the telescope pointing to Alt/Az coordinates.

        This method converts the predicted camera coordinate offsets w.r.t. the telescope pointing
        in the provided table to Alt/Az coordinates. It also removes the unnecessary columns
        from the table that do not the ctapipe DL2 data format.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the trigger time, telescope pointing, and predicted camera coordinate offsets.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the Alt/Az coordinates following the ctapipe DL2 data format.
        """
        # Get the telescope ID from the table
        tel_id = table["tel_id"][0]
        # Set the telescope position
        tel_ground_frame = self.dl1dh_reader.subarray.tel_coords[
            self.dl1dh_reader.subarray.tel_ids_to_indices(tel_id)
        ]
        # Set the trigger timestamp based on the process type
        if self.dl1dh_reader.process_type == ProcessType.Simulation:
            trigger_time = LST_EPOCH
        elif self.dl1dh_reader.process_type == ProcessType.Observation:
            trigger_time = table["time"]
        # Set the telescope pointing with the trigger timestamp and the telescope position
        altaz = AltAz(
            location=tel_ground_frame.to_earth_location(),
            obstime=trigger_time,
        )
        # Set the telescope pointing
        tel_pointing = SkyCoord(
            az=table["pointing_azimuth"],
            alt=table["pointing_altitude"],
            frame=altaz,
        )
        # Set the camera frame with the focal length and rotation of the camera
        camera_frame = CameraFrame(
            focal_length=self.dl1dh_reader.subarray.tel[
                tel_id
            ].camera.geometry.frame.focal_length,
            rotation=self.dl1dh_reader.pix_rotation[tel_id],
            telescope_pointing=tel_pointing,
        )
        # Set the camera coordinate offset
        cam_coord_offset = SkyCoord(
            x=table["cam_coord_offset_x"],
            y=table["cam_coord_offset_y"],
            frame=camera_frame,
        )
        # tel_identifiers = tel_identifiers[tel_identifiers["tel_id"] == tel_id]
        # Transform the true Alt/Az coordinates to camera coordinates
        reco_direction = cam_coord_offset.transform_to(altaz)
        # Add the reconstructed direction (az, alt) to the prediction table
        table.add_column(
            reco_direction.az.to(u.deg),
            name=f"{self.prefixes['cameradirection']}_tel_az",
        )
        table.add_column(
            reco_direction.alt.to(u.deg),
            name=f"{self.prefixes['cameradirection']}_tel_alt",
        )
        # Remove unnecessary columns from the table that do not the ctapipe DL2 data format
        table.remove_columns(
            [
                "time",
                "pointing_azimuth",
                "pointing_altitude",
                "cam_coord_offset_x",
                "cam_coord_offset_y",
            ]
        )
        return table

    def _transform_spher_coord_offsets_to_sky(self, table) -> Table:
        """
        Transform the predicted spherical offsets w.r.t. the telescope pointing to Alt/Az coordinates.

        This method converts the predicted spherical offsets w.r.t. the telescope pointing
        in the provided table to Alt/Az coordinates. It also removes the unnecessary columns
        from the table that do not the ctapipe DL2 data format.

        Parameters:
        -----------
        table : astropy.table.Table
            A Table containing the trigger time, telescope pointing, and predicted spherical offsets.

        Returns:
        --------
        table : astropy.table.Table
            A Table with the Alt/Az coordinates following the ctapipe DL2 data format.
        """

        # Set the trigger timestamp based on the process type
        if self.dl1dh_reader.process_type == ProcessType.Simulation:
            trigger_time = LST_EPOCH
        elif self.dl1dh_reader.process_type == ProcessType.Observation:
            trigger_time = table["time"]
        # Set the AltAz frame with the reference location and time
        altaz = AltAz(
            location=self.dl1dh_reader.subarray.reference_location,
            obstime=trigger_time,
        )
        # Set the array pointing
        array_pointing = SkyCoord(
            az=table["pointing_azimuth"],
            alt=table["pointing_altitude"],
            frame=altaz,
        )
        # Set the nominal frame with the array pointing
        nom_frame = NominalFrame(
            origin=array_pointing,
            location=self.dl1dh_reader.subarray.reference_location,
            obstime=trigger_time,
        )
        # Set the reco direction in (fov_lon, fov_lat) coordinates
        reco_direction = SkyCoord(
            fov_lon=table["fov_lon"],
            fov_lat=table["fov_lat"],
            frame=nom_frame,
        )
        # Transform the reco direction from nominal frame to the AltAz frame
        sky_coord = reco_direction.transform_to(altaz)
        # Add the reconstructed direction (az, alt) to the prediction table
        table.add_column(
            sky_coord.az.to(u.deg), name=f"{self.prefixes['skydirection']}_az"
        )
        table.add_column(
            sky_coord.alt.to(u.deg), name=f"{self.prefixes['skydirection']}_alt"
        )
        # Remove unnecessary columns from the table that do not the ctapipe DL2 data format
        table.remove_columns(
            [
                "time",
                "pointing_azimuth",
                "pointing_altitude",
                "fov_lon",
                "fov_lat",
            ]
        )
        return table

    def _store_pointing(self, all_identifiers):
        """
        Store the telescope pointing table from  to the output file.

        Parameters:
        -----------
        all_identifiers : astropy.table.Table
            Table containing the telescope pointing information.
        """

        # Initialize the pointing interpolator from ctapipe
        pointing_interpolator = PointingInterpolator(
            bounds_error=False, extrapolate=True
        )
        pointing_info = []
        for tel_id in self.dl1dh_reader.selected_telescopes[self.dl1dh_reader.tel_type]:
            # Get the telescope pointing from the dl1dh reader
            tel_pointing = self.dl1dh_reader.telescope_pointings[f"tel_{tel_id:03d}"]
            # Add the telescope pointing table to the pointing interpolator
            pointing_interpolator.add_table(tel_id, tel_pointing)
            tel_identifiers = all_identifiers.copy()
            if self.dl1dh_reader.mode == "mono":
                tel_identifiers = tel_identifiers[tel_identifiers["tel_id"] == tel_id]
            # Interpolate the telescope pointing
            tel_altitude, tel_azimuth = pointing_interpolator(
                tel_id, tel_identifiers["time"]
            )
            tel_identifiers.add_column(tel_azimuth, name="pointing_azimuth")
            tel_identifiers.add_column(tel_altitude, name="pointing_altitude")
            pointing_info.append(tel_identifiers)
            if self.dl1dh_reader.mode == "mono":
                tel_pointing_table = Table(
                    {
                        "time": tel_identifiers["time"],
                        "azimuth": tel_identifiers["pointing_azimuth"],
                        "altitude": tel_identifiers["pointing_altitude"],
                    }
                )
                write_table(
                    tel_pointing_table,
                    self._output_target,
                    f"{DL1_TEL_POINTING_GROUP}/tel_{tel_id:03d}",
                )
                self.log.info(
                    "DL1 telescope pointing table was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL1_TEL_POINTING_GROUP}/tel_{tel_id:03d}",
                )
        pointing_info = vstack(pointing_info)
        if self.dl1dh_reader.mode == "stereo":
            # Group the pointing information by subarray event keys
            pointing_info_grouped = pointing_info.group_by(SUBARRAY_EVENT_KEYS)
            pointing_mean = pointing_info_grouped.groups.aggregate(np.mean)
            pointing_mean.remove_columns(["time"])
            pointing_info = join(
                all_identifiers,
                pointing_mean,
                keys=SUBARRAY_EVENT_KEYS,
            )
            # TODO: use keep_order for astropy v7.0.0
            pointing_info.sort(SUBARRAY_EVENT_KEYS)
            # Create the pointing table
            pointing_table = Table(
                {
                    "time": pointing_info["time"],
                    "array_azimuth": pointing_info["pointing_azimuth"],
                    "array_altitude": pointing_info["pointing_altitude"],
                    "array_ra": np.nan * np.ones(len(pointing_info)),
                    "array_dec": np.nan * np.ones(len(pointing_info)),
                }
            )
            # Save the pointing table to the output file
            write_table(
                pointing_table,
                self._output_target,
                DL1_SUBARRAY_POINTING_GROUP,
            )
            self.log.info(
                "DL1 subarray pointing table was stored in '%s' under '%s'",
                self.output_path,
                DL1_SUBARRAY_POINTING_GROUP,
            )
        return pointing_info

    def _create_feature_vectors_table(
        self,
        example_identifiers,
        nonexample_identifiers=None,
        particletype_feature_vectors=None,
        energy_feature_vectors=None,
        direction_feature_vectors=None,
    ):
        """
        Create the table for the DL1 feature vectors.

        This method creates a table with the DL1 feature vectors for the example identifiers and fill NaNs for
        non-example identifiers. The feature vectors are stored in the columns of the table. The table also
        contains a column for the valid predictions.

        Parameters:
        -----------
        example_identifiers : astropy.table.Table
            Table containing the example identifiers.
        nonexample_identifiers : astropy.table.Table or None
            Table containing the non-example identifiers to fill the NaNs.
        particletype_feature_vectors : np.ndarray or None
            Array containing the particletype feature vectors.
        energy_feature_vectors : np.ndarray or None
            Array containing the energy feature vectors.
        direction_feature_vectors : np.ndarray or None
            Array containing the direction feature vectors.

        Returns:
        --------
        feature_vector_table : astropy.table.Table
            Table containing the DL1 feature vectors for the example and non-example identifiers.
        """
        # Create the feature vector table
        feature_vector_table = example_identifiers.copy()
        columns_list, shapes_list = [], []
        if particletype_feature_vectors is not None:
            is_valid_col = ~np.isnan(
                np.min(particletype_feature_vectors, axis=1), dtype=bool
            )
            feature_vector_table.add_column(
                particletype_feature_vectors,
                name=f"{self.prefixes['all']}_tel_particletype_feature_vectors",
            )
            if nonexample_identifiers is not None:
                columns_list.append(
                    f"{self.prefixes['all']}_tel_particletype_feature_vectors"
                )
                shapes_list.append(
                    (
                        len(nonexample_identifiers),
                        particletype_feature_vectors.shape[1],
                    )
                )
        if energy_feature_vectors is not None:
            is_valid_col = ~np.isnan(np.min(energy_feature_vectors, axis=1), dtype=bool)
            feature_vector_table.add_column(
                energy_feature_vectors,
                name=f"{self.prefixes['all']}_tel_energy_feature_vectors",
            )
            if nonexample_identifiers is not None:
                columns_list.append(
                    f"{self.prefixes['all']}_tel_energy_feature_vectors"
                )
                shapes_list.append(
                    (
                        len(nonexample_identifiers),
                        energy_feature_vectors.shape[1],
                    )
                )
        if direction_feature_vectors is not None:
            feature_vector_table.remove_columns(
                ["pointing_azimuth", "pointing_altitude", "time"]
            )
            is_valid_col = ~np.isnan(
                np.min(direction_feature_vectors, axis=1), dtype=bool
            )
            feature_vector_table.add_column(
                direction_feature_vectors,
                name=f"{self.prefixes['all']}_tel_geometry_feature_vectors",
            )
            if nonexample_identifiers is not None:
                columns_list.append(
                    f"{self.prefixes['all']}_tel_geometry_feature_vectors"
                )
                shapes_list.append(
                    (
                        len(nonexample_identifiers),
                        direction_feature_vectors.shape[1],
                    )
                )
        # Produce output table with NaNs for missing predictions
        if nonexample_identifiers is not None:
            if len(nonexample_identifiers) > 0:
                nan_table = self._create_nan_table(
                    nonexample_identifiers,
                    columns=columns_list,
                    shapes=shapes_list,
                    reco_task="all",
                )
                feature_vector_table = vstack([feature_vector_table, nan_table])
                is_valid_col = np.concatenate(
                    (is_valid_col, np.zeros(len(nonexample_identifiers), dtype=bool))
                )
        # Add is_valid column to the feature vector table
        feature_vector_table.add_column(
            is_valid_col,
            name=f"{self.prefixes['all']}_tel_is_valid",
        )
        return feature_vector_table
