"""
Base (abstract) tool to predict the gammaness, energy and arrival direction using ``CTLearnModel`` on R1/DL1 data using the ``DLDataReader`` and ``KerasSequence``/``PyTorchDataset``.
"""

__all__ = [
    "PredictCTLearnModel",
]

import atexit
import uuid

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
from ctlearn.core.utils import get_stereo_group_keys
from ctlearn.inference.engines import load_inference_engine
from ctlearn.tools.utils import (
    FrameworkType,
    model_conv_backend,
    setup_framework,
    validate_conv_backend,
    validate_saved_reader_config,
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

    output_path = Path(
        default_value="./output.dl2.h5",
        allow_none=False,
        help="Output path to save the dl2 prediction results",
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
    }

    classes = classes_with_traits(DLDataReader)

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
        # Copy selected tables from the input file to the output file
        self.log.info("Copying to output destination.")
        with HDF5Merger(
            self.output_path, dl2_subarray=False, dl2_telescope=False, parent=self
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
            atexit.register(self.strategy._extended._collective_ops._lock.locked)  # type: ignore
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
        elif self.framework_type == FrameworkType.ONNX:
            self.log.info("Using ONNX Runtime inference backend.")
        elif self.framework_type == FrameworkType.TENSORRT:
            self.log.info("Using TensorRT inference backend.")
        # Set up the data reader
        self.log.info("Loading data reader:")
        self.log.info("For a large dataset, this may take a while...")
        self.dl1dh_reader = DLDataReader.from_name(
            self.dl1dh_reader_type,
            input_url_signal=[self.input_url],
            parent=self,
        )
        if (
            int(self.dl1dh_reader.data_format_version.split(".")[0].replace("v", ""))
            >= 8
        ):
            self.subarray_trigger_table_path = DL0_SUBARRAY_TRIGGER_TABLE
            self.tel_trigger_table_path = DL0_TEL_TRIGGER_TABLE
        else:
            self.subarray_trigger_table_path = DL1_SUBARRAY_TRIGGER_TABLE
            self.tel_trigger_table_path = DL1_TEL_TRIGGER_TABLE
        self.log.info("Number of events loaded: %s", self.dl1dh_reader.get_n_events())
        # Check if the number of events is enough to form a batch
        if self.dl1dh_reader.get_n_events() < self.batch_size:
            raise ToolConfigurationError(
                f"{self.dl1dh_reader.get_n_events()} events are not enough "
                f"to form a batch of size {self.batch_size}. Reduce the batch size."
            )
        # Set the indices for the data loaders
        self.indices = list(range(self.dl1dh_reader.get_n_events()))
        self.last_batch_size = len(self.indices) % (self.batch_size * self.num_devices)
        # Ensure subarray consistency in the output file
        self._ensure_subarray_consistency()

    def finish(self):
        """
        Perform final cleanup and save metadata after the core logic completes.

        This method writes provenance data (such as configuration and execution context)
        to the output file, finalizes tables, and ensures all file handlers are safely closed.
        """
        # Overwrite CTAO reference metadata to the output file
        self._overwrite_meta()
        self.log.info("Tool is shutting down")

    def _overwrite_meta(self):
        """Overwrite CTAO metadata in the output file."""
        ctao_metadata = read_ctao_metadata(self.output_path)
        with tables.open_file(self.output_path, mode="r+") as h5_file:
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
            self.input_url,
            focal_length_choice=self.dl1dh_reader.focal_length_choice,
        )
        if SubarrayDescription.check_matching_subarrays(
            [input_subarray, self.dl1dh_reader.subarray]
        ):
            return

        # From the merger tool a SubarrayDescription for the full array is already stored
        # in the output file. We need to remove it to avoid conflicts when storing
        # the new SubarrayDescription for the selected telescopes.
        with tables.open_file(self.output_path, mode="a") as h5file:
            h5file.remove_node("/configuration/instrument", recursive=True)
        selected_subarray = input_subarray.select_subarray(
            set(self.dl1dh_reader.tel_ids)
        )
        selected_subarray.to_hdf(self.output_path)
        self.log.info("SubarrayDescription was stored in '%s'", self.output_path)
        tel_trigger_table = read_table(
            self.output_path,
            self.tel_trigger_table_path,
        )
        mask = np.isin(tel_trigger_table["tel_id"], self.dl1dh_reader.tel_ids)
        tel_trigger_table = tel_trigger_table[mask]
        tel_trigger_table.sort(TEL_EVENT_KEYS)

        write_table(
            tel_trigger_table,
            self.output_path,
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
            self.output_path,
            self.subarray_trigger_table_path,
            overwrite=True,
        )
        # Update the simulation shower table to keep only events present in the subarray trigger table
        if self.dl1dh_reader.process_type == ProcessType.Simulation:
            subarray_trigger_table.keep_columns(SUBARRAY_EVENT_KEYS)
            sim_shower_table = read_table(
                self.output_path,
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
                self.output_path,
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
        with tables.open_file(self.output_path, mode="r+") as h5_file:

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

    def _predict_with_model(self, model_path, task_name=None):
        """Select the framework to load and predict the data."""
        if self.framework_type == FrameworkType.KERAS:
            return self._predict_with_keras_model(model_path)
        elif self.framework_type == FrameworkType.PYTORCH:
            return self._predict_with_pytorch_model(model_path)
        elif self.framework_type in (FrameworkType.ONNX, FrameworkType.TENSORRT):
            return self._predict_with_inference_engine(model_path, task_name=task_name)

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
        import keras

        from ctlearn.io.keras.sequence import KerasSequence

        # Create a new KerasSequence for each task
        # It turned out to be more robust to initialize the KerasSequence separately.
        data_loader = KerasSequence(
            self.dl1dh_reader,
            self.indices,
            tasks=[],
            batch_size=self.batch_size * self.num_devices,
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )
        # Keras is only considering the last complete batch.
        # In prediction mode we don't want to loose the last
        # incomplete batch, so we are creating an additional
        # batch generator for the remaining events.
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
        # Load the model from the specified path
        model = keras.saving.load_model(model_path)
        # Validate that the image mapper(s) and the loaded model's conv backend agree
        validate_conv_backend(
            self.dl1dh_reader.image_mappers, model_conv_backend(model)
        )
        prediction_colname = (
            "type"
            if isinstance(model.layers[-1], keras.layers.Softmax)
            else model.layers[-1].name
        )
        backbone_model, feature_vectors = None, None
        if self.dl1_features:
            # Get the backbone model which is the second layer of the model
            backbone_model = model.get_layer(index=1)
            # Create a new head model with the same layers as the original model.
            # The output of the backbone model is the input of the head model.
            backbone_output_shape = keras.Input(model.layers[2].input.shape[1:])
            x = backbone_output_shape
            for layer in model.layers[2:]:
                x = layer(x)
            head = keras.Model(inputs=backbone_output_shape, outputs=x)
            # Apply the backbone model with the data loader to retrieve the feature vectors
            try:
                feature_vectors = backbone_model.predict(data_loader)
            except ValueError as err:
                if str(err).startswith("Input 0 of layer"):
                    raise ToolConfigurationError(
                        "Model input shape does not match the prediction data. "
                        "This is usually caused by selecting the wrong telescope_id. "
                        "Please ensure the telescope configuration matches the one used for training."
                    ) from err
                raise
            # Apply the head model with the feature vectors to retrieve the prediction
            predict_data = Table({prediction_colname: head.predict(feature_vectors)})
            # Predict the last batch and stack the results to the prediction data
            if data_loader_last_batch is not None:
                feature_vectors_last_batch = backbone_model.predict(
                    data_loader_last_batch
                )
                feature_vectors = np.concatenate(
                    (feature_vectors, feature_vectors_last_batch)
                )
                predict_data = vstack(
                    [
                        predict_data,
                        Table(
                            {
                                prediction_colname: head.predict(
                                    feature_vectors_last_batch
                                )
                            }
                        ),
                    ]
                )
        else:
            # Predict the data using the loaded model
            try:
                predict_data = model.predict(data_loader)
            except ValueError as err:
                if str(err).startswith("Input 0 of layer"):
                    raise ToolConfigurationError(
                        "Model input shape does not match the prediction data. "
                        "This is usually caused by selecting the wrong telescope_id. "
                        "Please ensure the telescope configuration matches the one used for training."
                    ) from err
                raise
            # Create a astropy table with the prediction results
            # The classification task has a softmax layer as the last layer
            # which returns the probabilities for each class in an array, while
            # the regression tasks have output neurons which returns the
            # predicted value for the task in a dictionary.
            if prediction_colname == "type":
                predict_data = Table({prediction_colname: predict_data})
            else:
                predict_data = Table(predict_data)
            # Predict the last batch and stack the results to the prediction data
            if data_loader_last_batch is not None:
                predict_data_last_batch = model.predict(data_loader_last_batch)
                if prediction_colname == "type":
                    predict_data_last_batch = Table(
                        {prediction_colname: predict_data_last_batch}
                    )
                else:
                    predict_data_last_batch = Table(predict_data_last_batch)
                predict_data = vstack([predict_data, predict_data_last_batch])
        return predict_data, feature_vectors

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
        # Load the model and make sure it is not a state dict
        import torch
        import torch.nn as nn
        from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

        from ctlearn.io.pytorch.dataset import PyTorchDataset

        model = torch.load(model_path, map_location=self.device, weights_only=False)

        # Extract model and check config if it's a checkpoint dictionary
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
        # Validate that the image mapper(s) and the loaded model's conv backend agree
        validate_conv_backend(
            self.dl1dh_reader.image_mappers, model_conv_backend(model)
        )
        model.eval()
        # PyTorch DataLoaders natively handle drop_last=False,
        # so we don't need a separate generator for incomplete batches.
        # Replace 'PyTorchDataset' with your actual PyTorch Dataset implementation
        dataset = PyTorchDataset(
            self.dl1dh_reader,
            self.indices,
            tasks=[],
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )
        # Request whole batches from the dataset (one DLDataReader call per batch
        # instead of one per event), which is crucial for the stereo performance.
        data_loader = DataLoader(
            dataset,
            sampler=BatchSampler(
                SequentialSampler(dataset),
                batch_size=self.batch_size * self.num_devices,
                drop_last=False,
            ),
            batch_size=None,
            pin_memory=torch.cuda.is_available(),
        )
        predictions_dict, feature_vectors_list = {}, []
        with torch.no_grad():
            for batch in data_loader:  # Iterate over DataLoader without subscripting
                inputs = batch[0].to(self.device)
                predictions, features = model(inputs)
                if self.dl1_features:
                    feature_vectors_list.append(features.cpu().numpy())
                # Standardize model outputs into predictions_dict using self.heads_dict
                if isinstance(predictions, torch.Tensor):
                    task_name = list(model.head.heads_dict.keys())[0]
                    predictions_dict.setdefault(task_name, []).append(
                        predictions.cpu().numpy()
                    )
                elif isinstance(predictions, dict):
                    for task_name, output_tensor in predictions.items():
                        predictions_dict.setdefault(task_name, []).append(
                            output_tensor.cpu().numpy()
                        )
        # Concatenate batched prediction arrays and format into Astropy Table
        predict_data = Table(
            {
                task_name: np.concatenate(batches, axis=0)
                for task_name, batches in predictions_dict.items()
            }
        )
        # Concatenate features if extracted
        feature_vectors = (
            np.concatenate(feature_vectors_list, axis=0)
            if self.dl1_features and feature_vectors_list
            else None
        )
        return predict_data, feature_vectors

    def _predict_with_inference_engine(self, model_path, task_name=None):
        """Load and predict with an ONNX Runtime or TensorRT inference engine."""
        import pathlib

        engine_cache = getattr(self, "_inference_result_cache", None)
        if engine_cache is None:
            engine_cache = {}
            self._inference_result_cache = engine_cache

        resolved = str(pathlib.Path(model_path).resolve())
        if resolved in engine_cache:
            predict_data, feature_vectors_by_task, type_is_logits = engine_cache[
                resolved
            ]
            self._last_type_output_is_logits = type_is_logits
            if feature_vectors_by_task is None:
                return predict_data, None
            if task_name and task_name in feature_vectors_by_task:
                return predict_data, feature_vectors_by_task[task_name]
            return predict_data, next(iter(feature_vectors_by_task.values()))

        engine = load_inference_engine(model_path)
        self._last_type_output_is_logits = engine.type_output_is_logits

        saved_config = engine.metadata.get("ctlearn_config", {})
        current_config = dict(self.config) if self.config else {}
        validate_saved_reader_config(saved_config, current_config)

        if self.dl1_features and not engine.include_features:
            raise ToolConfigurationError(
                f"Model '{model_path}' was exported without feature outputs; "
                "re-export with --include-features to use --dl1-features."
            )

        skip_cpu_mapping = bool(
            engine.embedded_mapper and hasattr(self.dl1dh_reader, "image_mappers")
        )
        if not skip_cpu_mapping and hasattr(self.dl1dh_reader, "image_mappers"):
            validate_conv_backend(
                self.dl1dh_reader.image_mappers, model_conv_backend(engine)
            )
        if (
            skip_cpu_mapping
            and self.dl1dh_reader.mode == "stereo"
            and not self.stack_telescope_images
        ):
            raise ToolConfigurationError(
                "Embedded-mapper stereo inference in PredictCTLearnModel requires "
                "stack_telescope_images=True."
            )
        if (
            skip_cpu_mapping
            and self.dl1dh_reader.mode == "mono"
            and engine.n_channels is not None
        ):
            reader_channels = getattr(self.dl1dh_reader, "channels", None)
            if (
                reader_channels is not None
                and len(reader_channels) != engine.n_channels
            ):
                raise ToolConfigurationError(
                    f"Model expects {engine.n_channels} input channels, "
                    f"but DLDataReader has {len(reader_channels)}."
                )
        predictions_dict: dict[str, list[np.ndarray]] = {}
        feature_vectors_dict: dict[str, list[np.ndarray]] = {}
        batch_step = self.batch_size * self.num_devices

        if skip_cpu_mapping:
            self.log.info(
                "Engine '%s' embeds ImageMapper; skipping CPU image mapping.",
                model_path,
            )
            orig_map_fns = {
                cam: mapper.map_image
                for cam, mapper in self.dl1dh_reader.image_mappers.items()
            }
            orig_input_shape = (
                dict(self.dl1dh_reader.input_shape)
                if isinstance(self.dl1dh_reader.input_shape, dict)
                else self.dl1dh_reader.input_shape
            )
            try:
                for cam, mapper in self.dl1dh_reader.image_mappers.items():
                    mapper.map_image = lambda raw: raw
                    if (
                        engine.n_pixels is not None
                        and mapper.n_pixels != engine.n_pixels
                    ):
                        raise ToolConfigurationError(
                            f"Model expects {engine.n_pixels} raw camera pixels, "
                            f"but '{cam}' mapper has {mapper.n_pixels}."
                        )
                if self.dl1dh_reader.mode == "stereo" and isinstance(
                    self.dl1dh_reader.input_shape, dict
                ):
                    for tel_type, shape_val in list(
                        self.dl1dh_reader.input_shape.items()
                    ):
                        cam = self.dl1dh_reader._get_camera_type(tel_type)
                        n_pix = self.dl1dh_reader.image_mappers[cam].n_pixels
                        self.dl1dh_reader.input_shape[tel_type] = (
                            shape_val[0],
                            n_pix,
                            shape_val[-1],
                        )

                for start in range(0, len(self.indices), batch_step):
                    batch_indices = self.indices[start : start + batch_step]
                    if self.dl1dh_reader.mode == "mono":
                        batch = self.dl1dh_reader.generate_mono_batch(batch_indices)
                        raw_arr = np.asarray(batch["features"].data, dtype=np.float32)
                    else:
                        batch = self.dl1dh_reader.generate_stereo_batch(batch_indices)
                        batch_grouped = batch.group_by(
                            get_stereo_group_keys(self.dl1dh_reader.process_type)
                        )
                        events = []
                        for group_element in batch_grouped.groups:
                            if self.sort_by_intensity:
                                group_element.sort(["hillas_intensity"], reverse=True)
                            plain = group_element["features"].data
                            if self.stack_telescope_images:
                                stacked = np.concatenate(
                                    [plain[i] for i in range(plain.shape[0])],
                                    axis=-1,
                                )
                                events.append(stacked)
                            else:
                                events.append(plain)
                        raw_arr = np.asarray(events, dtype=np.float32)

                    if raw_arr.ndim == 3 and engine.channels_first:
                        raw_arr = raw_arr.transpose(0, 2, 1)
                    fvs_dict, preds_dict = engine.predict_dict(
                        np.ascontiguousarray(raw_arr, dtype=np.float32)
                    )
                    for t_name, p_arr in preds_dict.items():
                        predictions_dict.setdefault(t_name, []).append(p_arr)
                    if self.dl1_features and fvs_dict is not None:
                        for t_name, f_arr in fvs_dict.items():
                            feature_vectors_dict.setdefault(t_name, []).append(f_arr)
            finally:
                for cam, orig_fn in orig_map_fns.items():
                    self.dl1dh_reader.image_mappers[cam].map_image = orig_fn
                self.dl1dh_reader.input_shape = orig_input_shape
        else:
            from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

            from ctlearn.io.pytorch.dataset import PyTorchDataset

            dataset = PyTorchDataset(
                self.dl1dh_reader,
                self.indices,
                tasks=[],
                sort_by_intensity=self.sort_by_intensity,
                stack_telescope_images=self.stack_telescope_images,
            )
            data_loader = DataLoader(
                dataset,
                sampler=BatchSampler(
                    SequentialSampler(dataset),
                    batch_size=batch_step,
                    drop_last=False,
                ),
                batch_size=None,
            )
            for batch in data_loader:
                batch_tensor = batch[0]
                arr = batch_tensor.detach().cpu().numpy()
                if arr.ndim == 4 and not engine.channels_first:
                    arr = arr.transpose(0, 2, 3, 1)
                fvs_dict, preds_dict = engine.predict_dict(
                    np.ascontiguousarray(arr, dtype=np.float32)
                )
                for t_name, p_arr in preds_dict.items():
                    predictions_dict.setdefault(t_name, []).append(p_arr)
                if self.dl1_features and fvs_dict is not None:
                    for t_name, f_arr in fvs_dict.items():
                        feature_vectors_dict.setdefault(t_name, []).append(f_arr)

        if (
            task_name
            and task_name not in predictions_dict
            and len(predictions_dict) == 1
        ):
            only_key = next(iter(predictions_dict))
            predictions_dict[task_name] = predictions_dict.pop(only_key)

        predict_data = Table(
            {
                t_name: np.concatenate(batches, axis=0)
                for t_name, batches in predictions_dict.items()
            }
        )
        feature_vectors_by_task = (
            {
                t_name: np.concatenate(batches, axis=0)
                for t_name, batches in feature_vectors_dict.items()
            }
            if self.dl1_features and feature_vectors_dict
            else None
        )
        engine_cache[resolved] = (
            predict_data,
            feature_vectors_by_task,
            engine.type_output_is_logits,
        )
        if feature_vectors_by_task is None:
            return predict_data, None
        if task_name and task_name in feature_vectors_by_task:
            return predict_data, feature_vectors_by_task[task_name]
        return predict_data, next(iter(feature_vectors_by_task.values()))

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
        # Predict the data using the loaded type_model
        predict_data, feature_vectors = self._predict_with_model(
            self.load_type_model_from, task_name="type"
        )
        # Create prediction table and add the predicted classification score ('gammaness')
        particletype_table = example_identifiers.copy()

        preds = predict_data["type"]
        if self.framework_type == FrameworkType.PYTORCH or (
            self.framework_type in (FrameworkType.ONNX, FrameworkType.TENSORRT)
            and getattr(self, "_last_type_output_is_logits", True)
        ):
            from scipy.special import softmax

            preds = softmax(preds, axis=1)

        particletype_table.add_column(
            preds.T[1], name=f"{self.prefixes['type']}_tel_prediction"
        )
        return particletype_table, feature_vectors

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
        # Predict the data using the loaded energy_model
        predict_data, feature_vectors = self._predict_with_model(
            self.load_energy_model_from, task_name="energy"
        )
        # Convert the reconstructed energy from log10(TeV) to TeV
        reco_energy = u.Quantity(
            np.power(10, np.squeeze(predict_data["energy"])),
            unit=u.TeV,
        )
        # Create prediction table and add the reconstructed energy in TeV
        energy_table = example_identifiers.copy()
        energy_table.add_column(
            reco_energy, name=f"{self.prefixes['energy']}_tel_energy"
        )
        return energy_table, feature_vectors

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
        # Predict the data using the loaded direction_model
        predict_data, feature_vectors = self._predict_with_model(
            self.load_cameradirection_model_from, task_name="cameradirection"
        )
        # For the direction task, the prediction is the camera coordinate offset in x and y
        # from the telescope pointing.
        cam_coord_offset_x = u.Quantity(predict_data["cameradirection"].T[0], unit=u.m)
        cam_coord_offset_y = u.Quantity(predict_data["cameradirection"].T[1], unit=u.m)
        # Create prediction table and add the reconstructed energy in TeV
        cameradirection_table = example_identifiers.copy()
        cameradirection_table.add_column(cam_coord_offset_x, name="cam_coord_offset_x")
        cameradirection_table.add_column(cam_coord_offset_y, name="cam_coord_offset_y")
        return cameradirection_table, feature_vectors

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
        # Predict the data using the loaded direction_model
        predict_data, feature_vectors = self._predict_with_model(
            self.load_skydirection_model_from, task_name="skydirection"
        )
        # For the direction task, the prediction is the spherical offset in fov_lon and fov_lat
        # from the telescope pointing.
        fov_lon = u.Quantity(predict_data["skydirection"].T[0], unit=u.deg)
        fov_lat = u.Quantity(predict_data["skydirection"].T[1], unit=u.deg)
        # Create prediction table and add the reconstructed fov_lon and fov_lat
        skydirection_table = example_identifiers.copy()
        skydirection_table.add_column(fov_lon, name="fov_lon")
        skydirection_table.add_column(fov_lat, name="fov_lat")
        return skydirection_table, feature_vectors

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
                    self.output_path,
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
                self.output_path,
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
