"""
Predict the gammaness, energy and arrival direction from lstchain DL1 data.
"""

__all__ = ["LST1PredictionTool"]

import atexit
import contextlib
import uuid
import weakref

import ctao_datamodel.models.dataproducts as dp
import numpy as np
import tables
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.table import Table, setdiff, vstack
from astropy.time import Time
from ctao_datamodel.models.common import SiteID
from ctapipe.containers import (
    ParticleClassificationContainer,
    ReconstructedEnergyContainer,
    ReconstructedGeometryContainer,
)
from ctapipe.coordinates import CameraFrame
from ctapipe.core import Provenance, Tool
from ctapipe.core.expression_engine import ExpressionError
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import (
    Bool,
    CaselessStrEnum,
    ComponentName,
    Dict,
    Int,
    List,
    Path,
    UseEnum,
    classes_with_traits,
    flag,
)
from ctapipe.instrument.optics import FocalLengthKind
from ctapipe.io import read_table, write_table
from ctapipe.io.datalevels import DataLevel
from ctapipe.io.datawriter import DATA_MODEL_VERSION
from ctapipe.io.hdf5dataformat import (
    DL1_SUBARRAY_TRIGGER_TABLE,
    DL1_TEL_GROUP,
    DL1_TEL_IMAGES_GROUP,
    DL1_TEL_PARAMETERS_GROUP,
    DL1_TEL_POINTING_GROUP,
    DL1_TEL_TRIGGER_TABLE,
    DL2_EVENT_STATISTICS_GROUP,
    DL2_SUBARRAY_ENERGY_GROUP,
    DL2_SUBARRAY_GEOMETRY_GROUP,
    DL2_SUBARRAY_GROUP,
    DL2_SUBARRAY_PARTICLETYPE_GROUP,
    DL2_TEL_ENERGY_GROUP,
    DL2_TEL_GEOMETRY_GROUP,
    DL2_TEL_GROUP,
    DL2_TEL_PARTICLETYPE_GROUP,
)
from ctapipe.io.metadata import (
    Contact,
    activity_from_provenance,
    read_ctao_metadata,
    to_ctao_data_level,
    write_product_metadata_hdf5,
)
from ctapipe.reco.utils import add_defaults_and_meta
from dl1_data_handler.core.mapper.image import ImageMapper
from dl1_data_handler.io.reader.base import TableQualityQuery
from pydantic import ValidationError

from ctlearn import __version__ as ctlearn_version
from ctlearn import get_repository_url
from ctlearn.io.fast_lst1 import (
    FastImageMapper,
    get_unmapped_images_batch,
    iter_lst1_single_pass_blocks,
    required_image_columns,
)
from ctlearn.io.memory import open_hdf5_input, open_hdf5_output
from ctlearn.tools.utils import (
    FrameworkType,
    get_lst1_subarray_description,
    model_conv_backend,
    setup_framework,
    validate_conv_backend,
    validate_trait_dict,
)

SUBARRAY_EVENT_KEYS = ["obs_id", "event_id"]
TELESCOPE_EVENT_KEYS = ["obs_id", "event_id", "tel_id"]
# Keyed weakly by the returned backbone object so persistent worker caches
# (which intercept Tool._load_model and reuse the returned tuple across Tool
# instances) still resolve the original full model without leaking memory.
_FULL_MODELS_BY_BACKBONE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class LST1PredictionTool(Tool):
    """
    Tool to predict the gammaness, energy and arrival direction from lstchain DL1 data.

    This tool is used to predict the gammaness, energy and arrival direction
    from pixel-wise image data in lstchain format. The tool loads the trained models
    from the specified paths and performs inference on the input data. The
    input data is expected to be in the DL1 format of lstchain and the output data is
    stored in the DL2 format of ctapipe. Besides the DL2 predictions, the tool creates
    the SubarrayDescription of the LST-1 telescope and stores it in the output file.
    In addition, the tool also creates the trigger, pointing and DL1 parameters tables
    and stores them in the output file.

    CAUTION: The tool is designed to work with the DL1 data format of lstchain only.
    """

    name = "ctlearn-predict-LST1"
    description = __doc__

    examples = """
    To predict from DL1 lstchain data using trained CTLearn models:
    > ctlearn-predict-LST1 \
        --input_url input.subrun.lstchain.dl1.h5 \
        --LST1PredictionTool.batch_size=64 \
        --LST1PredictionTool.channels=cleaned_image \
        --LST1PredictionTool.channels=cleaned_relative_peak_time \
        --LST1PredictionTool.image_mapper_type=BilinearMapper \
        --type_model="/path/to/your/type/ctlearn_model(.keras/.pth)" \
        --energy_model="/path/to/your/energy/ctlearn_model(.keras/.pth)" \
        --cameradirection_model="/path/to/your/direction/ctlearn_model(.keras/.pth)" \
        --output output.dl2.h5 \
        --overwrite \
    """

    input_url = Path(
        help="Input LST-1 HDF5 files including pixel-wise image data",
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
        default_value=False,
        allow_none=False,
        help="Set whether to include dl2 telescope-event-wise data in the output file.",
    ).tag(config=True)

    dl2_subarray = Bool(
        default_value=True,
        allow_none=False,
        help="Set whether to include dl2 subarray-event-wise data in the output file.",
    ).tag(config=True)

    prefixes = Dict(
        default_value={
            "type": "CTLearnClassifier",
            "energy": "CTLearnRegressor",
            "cameradirection": "CTLearnCameraReconstructor",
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
            "Path to a Keras model file (Keras3) "
            "for the classification of the primary particle type."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    load_energy_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras model file (Keras3) "
            "for the regression of the primary particle energy."
        ),
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=True,
    ).tag(config=True)

    load_cameradirection_model_from = Path(
        default_value=None,
        help=(
            "Path to a Keras model file (Keras3) "
            "for the regression of the primary particle arrival direction "
            "based on the camera coordinate offsets."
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

    io_chunk_size = Int(
        default_value=4096,
        allow_none=False,
        min=1,
        help="Number of surviving rows to read per PyTables macro-block.",
    ).tag(config=True)

    prefetch = Bool(
        default_value=True,
        allow_none=False,
        help="Prefetch PyTables image macro-blocks in a background thread.",
    ).tag(config=True)

    channels = List(
        trait=CaselessStrEnum(
            [
                "image",
                "cleaned_image",
                "peak_time",
                "relative_peak_time",
                "cleaned_peak_time",
                "cleaned_relative_peak_time",
            ]
        ),
        default_value=["cleaned_image", "cleaned_relative_peak_time"],
        allow_none=False,
        help=(
            "Set the input channels to be loaded from the DL1 event data. "
            "image: integrated charges, "
            "cleaned_image: integrated charges cleaned with the DL1 cleaning mask, "
            "peak_time: extracted peak arrival times, "
            "relative_peak_time: extracted relative peak arrival times, "
            "cleaned_peak_time: extracted peak arrival times cleaned with the DL1 cleaning mask, "
            "cleaned_relative_peak_time: extracted relative peak arrival times cleaned with the DL1 cleaning mask."
        ),
    ).tag(config=True)

    image_mapper_type = ComponentName(ImageMapper, default_value="BilinearMapper").tag(
        config=True
    )

    focal_length_choice = UseEnum(
        FocalLengthKind,
        default_value=FocalLengthKind.EFFECTIVE,
        help=(
            "If both nominal and effective focal lengths are available, "
            " which one to use for the `~ctapipe.coordinates.CameraFrame` attached"
            " to the `~ctapipe.instrument.CameraGeometry` instances in the"
            " `~ctapipe.instrument.SubarrayDescription` which will be used in"
            " CameraFrame to TelescopeFrame coordinate transforms."
            " The 'nominal' focal length is the one used during "
            " the simulation, the 'effective' focal length is computed using specialized "
            " ray-tracing from a point light source"
        ),
    ).tag(config=True)

    override_obs_id = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Use the given obs_id instead of the default one. "
            "Needed to merge subruns later with ctapipe-merge."
        ),
    ).tag(config=True)

    output_path = Path(
        default_value="./output.dl2.h5",
        allow_none=False,
        help="Output path to save the dl2 prediction results",
    ).tag(config=True)

    overwrite = Bool(help="Overwrite output file if it exists").tag(config=True)

    load_in_memory = Bool(
        default_value=False,
        allow_none=False,
        help=(
            "Load the input HDF5 file into RAM (PyTables H5FD_CORE) and buffer the "
            "output HDF5 file in RAM until final close. Reduces filesystem/NFS "
            "open/close and seek overhead; falls back automatically to disk I/O if "
            "available memory is insufficient."
        ),
    ).tag(config=True)

    aliases = {
        ("i", "input_url"): "LST1PredictionTool.input_url",
        ("t", "type_model"): "LST1PredictionTool.load_type_model_from",
        ("e", "energy_model"): "LST1PredictionTool.load_energy_model_from",
        (
            "d",
            "cameradirection_model",
        ): "LST1PredictionTool.load_cameradirection_model_from",
        ("o", "output"): "LST1PredictionTool.output_path",
    }

    flags = {
        "overwrite": (
            {"LST1PredictionTool": {"overwrite": True}},
            "Overwrite existing files",
        ),
    }

    flags = {
        **flag(
            "dl1-features",
            "LST1PredictionTool.dl1_features",
            "Include dl1 features",
            "Exclude dl1 features",
        ),
        **flag(
            "dl2-telescope",
            "LST1PredictionTool.dl2_telescope",
            "Include dl2 telescope-event-wise data in the output file",
            "Exclude dl2 telescope-event-wise data in the output file",
        ),
        **flag(
            "dl2-subarray",
            "LST1PredictionTool.dl2_subarray",
            "Include dl2 subarray-event-wise data in the output file",
            "Exclude dl2 subarray-event-wise data in the output file",
        ),
        **flag(
            "load-in-memory",
            "LST1PredictionTool.load_in_memory",
            "Load input/output HDF5 files in RAM (H5FD_CORE)",
            "Use standard disk-backed HDF5 I/O",
        ),
    }

    classes = classes_with_traits(ImageMapper)

    @property
    def _input_target(self):
        """Return open input PyTables handle if available, else ``input_url``."""
        h5 = getattr(self, "_input_h5", None)
        if h5 is not None and getattr(h5, "isopen", False):
            return h5
        return self.input_url

    @property
    def _output_target(self):
        """Return open output PyTables handle if available, else ``output_path``."""
        h5 = getattr(self, "_output_h5", None)
        if h5 is not None and getattr(h5, "isopen", False):
            return h5
        return self.output_path

    def _close_io_handles(self) -> None:
        """Close open input/output PyTables handles, flushing buffered writes."""
        out_h5 = getattr(self, "_output_h5", None)
        self._output_h5 = None
        in_h5 = getattr(self, "_input_h5", None)
        self._input_h5 = None
        try:
            if out_h5 is not None and getattr(out_h5, "isopen", False):
                out_h5.close()
        finally:
            if in_h5 is not None and getattr(in_h5, "isopen", False):
                in_h5.close()

    def setup(self):
        """
        Initialize the tool configuration, validate parameters, and setup data handlers.

        This method is the first part of the tool execution lifecycle. It validates input arguments,
        sets up the configuration dictionary, configures the output file, and prepares the DataReader
        to ensure everything is ready before the core processing begins.
        """
        self.activity_start_time = Time.now()
        self.log.info("ctlearn version %s", ctlearn_version)
        if self.input_url is None:
            raise ToolConfigurationError("input_url must be specified.")
        self._input_h5 = None
        self._output_h5 = None
        self._input_in_memory = False
        self._output_in_memory = False
        self._exit_stack.callback(self._close_io_handles)
        try:
            Provenance().add_input_file(
                self.input_url, role="DL1/Event", add_meta=False
            )
            # Validate the prefixes trait dictionary
            validate_trait_dict(
                self.prefixes, ["type", "energy", "cameradirection", "all"]
            )
            # Save dl1 image and parameters tree schemas and tel id for easy access
            self.image_table_path = "/dl1/event/telescope/image/LST_LSTCam"
            self.parameter_table_name = "/dl1/event/telescope/parameters/LST_LSTCam"
            self.tel_id = 1
            # Collect all configured model path attributes
            model_paths = [
                self.load_type_model_from,
                self.load_energy_model_from,
                self.load_cameradirection_model_from,
            ]
            # Reads the model paths and set up the Keras or PyTorch framework
            self.framework_type, self.num_devices, self.strategy, self.device = (
                setup_framework(model_paths)
            )
            for model_path in model_paths:
                if model_path is not None:
                    Provenance().add_input_file(
                        model_path, role="Model", add_meta=False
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
            self._loaded_full_models = {}
            # Load the models from the specified paths
            input_shape_type, self.backbone_type, self.head_type = self._load_model(
                self.load_type_model_from
            )
            input_shape_energy, self.backbone_energy, self.head_energy = (
                self._load_model(self.load_energy_model_from)
            )
            input_shape_direction, self.backbone_direction, self.head_direction = (
                self._load_model(self.load_cameradirection_model_from)
            )
            self.model_type = self._resolve_full_model(self.backbone_type)
            self.model_energy = self._resolve_full_model(self.backbone_energy)
            self.model_direction = self._resolve_full_model(self.backbone_direction)
            # Read table length and compression transforms in a single persistent HDF5 open
            self.transforms = {
                "image_scale": 0.0,
                "image_offset": 0,
                "peak_time_scale": 0.0,
                "peak_time_offset": 0,
            }
            self._input_h5, self._input_in_memory = open_hdf5_input(
                self.input_url,
                load_in_memory=self.load_in_memory,
                logger=self.log,
            )
            self._is_input_simulation = "/simulation" in self._input_h5.root
            img_node = self._input_h5.get_node(self.image_table_path)
            self.table_length = len(img_node)
            img_table_v_attrs = img_node._v_attrs
            if "CTAFIELD_3_TRANSFORM_SCALE" in img_table_v_attrs:
                self.transforms["image_scale"] = img_table_v_attrs[
                    "CTAFIELD_3_TRANSFORM_SCALE"
                ]
                self.transforms["image_offset"] = img_table_v_attrs[
                    "CTAFIELD_3_TRANSFORM_OFFSET"
                ]
            if "CTAFIELD_4_TRANSFORM_SCALE" in img_table_v_attrs:
                self.transforms["peak_time_scale"] = img_table_v_attrs[
                    "CTAFIELD_4_TRANSFORM_SCALE"
                ]
                self.transforms["peak_time_offset"] = img_table_v_attrs[
                    "CTAFIELD_4_TRANSFORM_OFFSET"
                ]
            # Get the SubarrayDescription of the LST-1 telescope
            self.subarray = get_lst1_subarray_description(
                focal_length_choice=self.focal_length_choice
            )
            # Initialize the Table data quality query
            self.quality_query = TableQualityQuery(parent=self)
            # Copy the pixel rotation of the camera geometry of the subarray in a variable
            # since the ImageMapper will be derotated the pixels. The pixel rotation
            # is needed to create a rotated camera frame in order to transform the
            # predicted camera coordinate offsets back to the correct Alt/Az coordinates.
            self.pix_rotation = self.subarray.tel[
                self.tel_id
            ].camera.geometry.pix_rotation
            # Create the ImageMapper
            self.image_mapper = ImageMapper.from_name(
                name=self.image_mapper_type,
                geometry=self.subarray.tel[self.tel_id].camera.geometry,
                subarray=self.subarray,
                parent=self,
            )
            self.fast_image_mapper = FastImageMapper(self.image_mapper)
            # Check if the input shape of the model matches the image shape of the ImageMapper
            for input_shape in [
                input_shape_type,
                input_shape_energy,
                input_shape_direction,
            ]:
                if (
                    input_shape is not None
                    and input_shape[0] != self.image_mapper.image_shape
                ):
                    raise ToolConfigurationError(
                        f"The input shape of the model ('{input_shape[0]}') does not match "
                        f"the image shape of the ImageMapper ('{self.image_mapper.image_shape}'). "
                        f"Use e.g. '--BilinearMapper.interpolation_image_shape={input_shape[0]}' ."
                    )
            # Validate that the ImageMapper and each loaded model's conv backend agree
            image_mappers = {self.image_mapper_type: self.image_mapper}
            for loaded_model in (
                self.backbone_type if self.load_type_model_from is not None else None,
                (
                    self.backbone_energy
                    if self.load_energy_model_from is not None
                    else None
                ),
                (
                    self.backbone_direction
                    if self.load_cameradirection_model_from is not None
                    else None
                ),
            ):
                if loaded_model is not None:
                    validate_conv_backend(
                        image_mappers, model_conv_backend(loaded_model)
                    )
            input_size = self.input_url.stat().st_size
            self._output_h5, self._output_in_memory = open_hdf5_output(
                self.output_path,
                mode="w",
                overwrite=self.overwrite,
                load_in_memory=self.load_in_memory,
                estimated_size_bytes=min(input_size, 512 * 1024**2),
                logger=self.log,
            )
            # Write the SubarrayDescription to the output file
            self.subarray.to_hdf(self._output_target, overwrite=self.overwrite)
            self.log.info("SubarrayDescription was stored in '%s'", self.output_path)
        except Exception:
            self._close_io_handles()
            raise

    def start(self):
        """
        Execute the core logic of the tool.

        Depending on the tool, this method either orchestrates the training and validation
        loops across epochs, or it iterates through the input dataset to generate
        and save model predictions to the output file.
        """
        all_identifiers = read_table(self._input_target, self.parameter_table_name)
        all_identifiers.meta = {}
        if self.override_obs_id is not None:
            all_identifiers["obs_id"] = self.override_obs_id
        self.obs_ids = np.unique(all_identifiers["obs_id"].data)
        self.obs_id = all_identifiers["obs_id"][0]
        parameter_table = all_identifiers.copy()
        tel_az = u.Quantity(parameter_table["az_tel"], unit=u.rad)
        tel_alt = u.Quantity(parameter_table["alt_tel"], unit=u.rad)
        event_type = parameter_table["event_type"]
        time = Time(parameter_table["dragon_time"] * u.s, format="unix")
        # Create the pointing table
        # This table is used to store the telescope pointing per event
        pointing_table = Table(
            {
                "time": time,
                "azimuth": tel_az,
                "altitude": tel_alt,
            }
        )
        write_table(
            pointing_table,
            self._output_target,
            f"{DL1_TEL_POINTING_GROUP}/tel_{self.tel_id:03d}",
            overwrite=self.overwrite,
        )
        self.log.info(
            "DL1 telescope pointing table was stored in '%s' under '%s'",
            self.output_path,
            f"{DL1_TEL_POINTING_GROUP}/tel_{self.tel_id:03d}",
        )
        # Set the time format to MJD since in the other table we store the time in MJD
        time.format = "mjd"
        # Keep only the necessary columns for the creation of tables
        all_identifiers.keep_columns(TELESCOPE_EVENT_KEYS)
        # Create the dl1 telescope trigger table
        trigger_table = all_identifiers.copy()
        trigger_table.add_column(time, name="time")
        trigger_table.add_column(-1, name="n_trigger_pixels")
        write_table(
            trigger_table,
            self._output_target,
            DL1_TEL_TRIGGER_TABLE,
            overwrite=self.overwrite,
        )
        self.log.info(
            "DL1 telescope trigger table was stored in '%s' under '%s'",
            self.output_path,
            DL1_TEL_TRIGGER_TABLE,
        )
        trigger_table.keep_columns(["obs_id", "event_id", "time"])
        trigger_table.add_column(
            np.ones((len(trigger_table), 1), dtype=bool), name="tel_with_trigger"
        )
        trigger_table.add_column(event_type, name="event_type")
        # Save the dl1 subrray trigger table to the output file
        write_table(
            trigger_table,
            self._output_target,
            DL1_SUBARRAY_TRIGGER_TABLE,
            overwrite=self.overwrite,
        )
        self.log.info(
            "DL1 subarray trigger table was stored in '%s' under '%s'",
            self.output_path,
            DL1_SUBARRAY_TRIGGER_TABLE,
        )
        # Create the dl1 parameters table
        parameter_table.rename_column("intensity", "hillas_intensity")
        parameter_table.rename_column("x", "hillas_x")
        parameter_table.rename_column("y", "hillas_y")
        parameter_table.rename_column("phi", "hillas_phi")
        parameter_table.rename_column("psi", "hillas_psi")
        parameter_table.rename_column("length", "hillas_length")
        parameter_table.rename_column("length_uncertainty", "hillas_length_uncertainty")
        parameter_table.rename_column("width", "hillas_width")
        parameter_table.rename_column("width_uncertainty", "hillas_width_uncertainty")
        parameter_table.rename_column("skewness", "hillas_skewness")
        parameter_table.rename_column("kurtosis", "hillas_kurtosis")
        parameter_table.rename_column("time_gradient", "timing_deviation")
        parameter_table.rename_column("intercept", "timing_intercept")
        parameter_table.rename_column("n_pixels", "morphology_n_pixels")
        parameter_table.rename_column("n_islands", "morphology_n_islands")
        parameter_table.keep_columns(
            [
                "obs_id",
                "event_id",
                "hillas_intensity",
                "hillas_x",
                "hillas_y",
                "hillas_phi",
                "hillas_psi",
                "hillas_length",
                "hillas_length_uncertainty",
                "hillas_width",
                "hillas_width_uncertainty",
                "hillas_skewness",
                "hillas_kurtosis",
                "timing_deviation",
                "timing_intercept",
                "morphology_n_pixels",
                "morphology_n_islands",
            ]
        )
        parameter_table.add_column(self.tel_id, name="tel_id", index=2)
        # Save the dl1 parameters table to the output file
        write_table(
            parameter_table,
            self._output_target,
            f"{DL1_TEL_PARAMETERS_GROUP}/tel_{self.tel_id:03d}",
            overwrite=self.overwrite,
        )
        self.log.info(
            "DL1 parameters table was stored in '%s' under '%s'",
            self.output_path,
            f"{DL1_TEL_PARAMETERS_GROUP}/tel_{self.tel_id:03d}",
        )

        # Add additional columns to the parameter table
        # which are not present in the original DL1 parameter table.
        # They are needed for applying the quality selection.
        parameter_table.add_column(event_type, name="event_type")
        parameter_table.add_column(tel_az, name="tel_az")
        parameter_table.add_column(tel_alt, name="tel_alt")
        parameter_table.add_column(time, name="time")
        # Only select cosmic events for the prediction
        parameter_table = parameter_table[parameter_table["event_type"] == 32]

        self.log.info("Starting the prediction...")
        image_quality_fallback = False
        if self.quality_query and len(parameter_table) > 0:
            try:
                passes_quality_checks = self.quality_query.get_table_mask(
                    parameter_table
                )
                parameter_table = parameter_table[passes_quality_checks]
            except ExpressionError:
                image_quality_fallback = True

        if image_quality_fallback and len(parameter_table) > 0:
            (
                valid_event_ids,
                tel_azimuth,
                tel_altitude,
                trigger_time,
                outputs,
            ) = self._predict_with_image_quality_fallback(parameter_table)
        else:
            (
                valid_event_ids,
                tel_azimuth,
                tel_altitude,
                trigger_time,
                outputs,
            ) = self._predict_fast_macro_blocks(parameter_table)

        prediction = outputs.get("type")
        energy = outputs.get("energy")
        cam_coord_offset_x = outputs.get("cam_x")
        cam_coord_offset_y = outputs.get("cam_y")
        classification_fvs = outputs.get("type_fvs")
        energy_fvs = outputs.get("energy_fvs")
        direction_fvs = outputs.get("direction_fvs")

        n_valid = len(valid_event_ids)
        # Create the prediction tables
        example_identifiers = Table(
            {
                "obs_id": np.full(n_valid, self.obs_id, dtype=int),
                "event_id": valid_event_ids,
                "tel_id": np.full(n_valid, self.tel_id, dtype=int),
            }
        )
        if np.all(all_identifiers["obs_id"].data == self.obs_id):
            nonexample_identifiers = all_identifiers[
                ~np.isin(all_identifiers["event_id"].data, valid_event_ids)
            ]
        else:
            nonexample_identifiers = setdiff(
                all_identifiers, example_identifiers, keys=TELESCOPE_EVENT_KEYS
            )
        if len(nonexample_identifiers) > 0:
            nonexample_identifiers.sort(TELESCOPE_EVENT_KEYS)
        # Create the feature vector table
        self._written_stats_paths = set()
        feature_vector_table = example_identifiers.copy()
        fvs_columns_list, fvs_shapes_list = [], []
        if self.load_type_model_from is not None:
            classification_tel_table = example_identifiers.copy()
            classification_tel_table.add_column(
                prediction, name=f"{self.prefixes['type']}_tel_prediction"
            )
            # Produce output table with NaNs for missing predictions
            if len(nonexample_identifiers) > 0:
                nan_table = self._create_nan_table(
                    nonexample_identifiers,
                    columns=[f"{self.prefixes['type']}_tel_prediction"],
                    shapes=[(len(nonexample_identifiers),)],
                )
                classification_tel_table = vstack([classification_tel_table, nan_table])
            classification_tel_table.sort(TELESCOPE_EVENT_KEYS)
            classification_is_valid = ~np.isnan(
                classification_tel_table[
                    f"{self.prefixes['type']}_tel_prediction"
                ].data,
                dtype=bool,
            )
            classification_tel_table.add_column(
                classification_is_valid,
                name=f"{self.prefixes['type']}_tel_is_valid",
            )
            # Add the default values and meta data to the table
            add_defaults_and_meta(
                classification_tel_table,
                ParticleClassificationContainer,
                prefix=self.prefixes["type"],
                add_tel_prefix=True,
            )
            # Save the prediction to the output file
            if self.dl2_telescope:
                write_table(
                    classification_tel_table,
                    self._output_target,
                    f"{DL2_TEL_PARTICLETYPE_GROUP}/{self.prefixes['type']}/tel_{self.tel_id:03d}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_TEL_PARTICLETYPE_GROUP}/{self.prefixes['type']}/tel_{self.tel_id:03d}",
                )
            # Write the mono telescope prediction to the subarray prediction table
            if self.dl2_subarray:
                classification_subarray_table = classification_tel_table.copy()
                classification_subarray_table.remove_column("tel_id")
                for colname in classification_subarray_table.colnames:
                    if "_tel_" in colname:
                        classification_subarray_table.rename_column(
                            colname, colname.replace("_tel", "")
                        )
                classification_subarray_table.add_column(
                    classification_is_valid[:, np.newaxis],
                    name=f"{self.prefixes['type']}_telescopes",
                )
                # Save the prediction to the output file
                write_table(
                    classification_subarray_table,
                    self._output_target,
                    f"{DL2_SUBARRAY_PARTICLETYPE_GROUP}/{self.prefixes['type']}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_SUBARRAY_PARTICLETYPE_GROUP}/{self.prefixes['type']}",
                )
            self._write_dl2_event_statistics("type")
            # Adding the feature vectors for the classification
            if self.dl1_features and classification_fvs is not None:
                is_valid_col = ~np.isnan(np.min(classification_fvs, axis=1), dtype=bool)
                feature_vector_table.add_column(
                    classification_fvs,
                    name=f"{self.prefixes['all']}_tel_particletype_feature_vectors",
                )
                if nonexample_identifiers is not None:
                    fvs_columns_list.append(
                        f"{self.prefixes['all']}_tel_particletype_feature_vectors"
                    )
                    fvs_shapes_list.append(
                        (
                            len(nonexample_identifiers),
                            classification_fvs.shape[1],
                        )
                    )
        if self.load_energy_model_from is not None:
            energy_tel_table = example_identifiers.copy()
            # Convert the reconstructed energy from log10(TeV) to TeV
            reco_energy = u.Quantity(
                np.power(10, np.asarray(energy, dtype=np.float32)), unit=u.TeV
            )
            # Add the reconstructed energy to the prediction table
            energy_tel_table.add_column(
                reco_energy, name=f"{self.prefixes['energy']}_tel_energy"
            )
            # Produce output table with NaNs for missing predictions
            if len(nonexample_identifiers) > 0:
                nan_table = self._create_nan_table(
                    nonexample_identifiers,
                    columns=[f"{self.prefixes['energy']}_tel_energy"],
                    shapes=[(len(nonexample_identifiers),)],
                )
                energy_tel_table = vstack([energy_tel_table, nan_table])
            energy_tel_table.sort(TELESCOPE_EVENT_KEYS)
            energy_is_valid = ~np.isnan(
                energy_tel_table[f"{self.prefixes['energy']}_tel_energy"].data,
                dtype=bool,
            )
            energy_tel_table.add_column(
                energy_is_valid,
                name=f"{self.prefixes['energy']}_tel_is_valid",
            )
            # Add the default values and meta data to the table
            add_defaults_and_meta(
                energy_tel_table,
                ReconstructedEnergyContainer,
                prefix=self.prefixes["energy"],
                add_tel_prefix=True,
            )
            # Save the prediction to the output file
            if self.dl2_telescope:
                write_table(
                    energy_tel_table,
                    self._output_target,
                    f"{DL2_TEL_ENERGY_GROUP}/{self.prefixes['energy']}/tel_{self.tel_id:03d}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_TEL_ENERGY_GROUP}/{self.prefixes['energy']}/tel_{self.tel_id:03d}",
                )
            # Write the mono telescope prediction to the subarray prediction table
            if self.dl2_subarray:
                energy_subarray_table = energy_tel_table.copy()
                energy_subarray_table.remove_column("tel_id")
                for colname in energy_subarray_table.colnames:
                    if "_tel_" in colname:
                        energy_subarray_table.rename_column(
                            colname, colname.replace("_tel", "")
                        )
                energy_subarray_table.add_column(
                    energy_is_valid[:, np.newaxis],
                    name=f"{self.prefixes['energy']}_telescopes",
                )
                # Save the prediction to the output file
                write_table(
                    energy_subarray_table,
                    self._output_target,
                    f"{DL2_SUBARRAY_ENERGY_GROUP}/{self.prefixes['energy']}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_SUBARRAY_ENERGY_GROUP}/{self.prefixes['energy']}",
                )
            self._write_dl2_event_statistics("energy")
            # Adding the feature vectors for the energy regression
            if self.dl1_features and energy_fvs is not None:
                is_valid_col = ~np.isnan(np.min(energy_fvs, axis=1), dtype=bool)
                feature_vector_table.add_column(
                    energy_fvs,
                    name=f"{self.prefixes['all']}_tel_energy_feature_vectors",
                )
                if nonexample_identifiers is not None:
                    fvs_columns_list.append(
                        f"{self.prefixes['all']}_tel_energy_feature_vectors"
                    )
                    fvs_shapes_list.append(
                        (
                            len(nonexample_identifiers),
                            energy_fvs.shape[1],
                        )
                    )
        if self.load_cameradirection_model_from is not None:
            direction_tel_table = example_identifiers.copy()
            if n_valid > 0:
                # Set the telescope position
                tel_ground_frame = self.subarray.tel_coords[
                    self.subarray.tel_ids_to_indices(self.tel_id)
                ]
                # Set the telescope pointing with the trigger timestamp and the telescope position
                trigger_time_obj = Time(trigger_time, format="mjd")
                altaz = AltAz(
                    location=tel_ground_frame.to_earth_location(),
                    obstime=trigger_time_obj,
                )
                # Set the telescope pointing
                tel_pointing = SkyCoord(
                    az=u.Quantity(tel_azimuth, unit=u.rad),
                    alt=u.Quantity(tel_altitude, unit=u.rad),
                    frame=altaz,
                )
                # Set a new camera frame with the pixel rotation of the camera
                camera_frame = CameraFrame(
                    focal_length=self.subarray.tel[
                        self.tel_id
                    ].camera.geometry.frame.focal_length,
                    rotation=self.pix_rotation,
                    telescope_pointing=tel_pointing,
                )
                # Set the camera coordinate offset
                cam_coord_offset = SkyCoord(
                    x=u.Quantity(cam_coord_offset_x, unit=u.m),
                    y=u.Quantity(cam_coord_offset_y, unit=u.m),
                    frame=camera_frame,
                )
                # Transform the camera coordinates to Alt/Az coordinates
                reco_direction = cam_coord_offset.transform_to(altaz)
                reco_az = reco_direction.az.to(u.deg)
                reco_alt = reco_direction.alt.to(u.deg)
            else:
                reco_az = u.Quantity([], unit=u.deg)
                reco_alt = u.Quantity([], unit=u.deg)
            # Add the reconstructed direction (az, alt) to the prediction table
            direction_tel_table.add_column(
                reco_az,
                name=f"{self.prefixes['cameradirection']}_tel_az",
            )
            direction_tel_table.add_column(
                reco_alt,
                name=f"{self.prefixes['cameradirection']}_tel_alt",
            )
            # Produce output table with NaNs for missing predictions
            if len(nonexample_identifiers) > 0:
                nan_table = self._create_nan_table(
                    nonexample_identifiers,
                    columns=[
                        f"{self.prefixes['cameradirection']}_tel_az",
                        f"{self.prefixes['cameradirection']}_tel_alt",
                    ],
                    shapes=[
                        (len(nonexample_identifiers),),
                        (len(nonexample_identifiers),),
                    ],
                )
                direction_tel_table = vstack([direction_tel_table, nan_table])
            direction_tel_table.keep_columns(
                TELESCOPE_EVENT_KEYS
                + [
                    f"{self.prefixes['cameradirection']}_tel_az",
                    f"{self.prefixes['cameradirection']}_tel_alt",
                ]
            )
            direction_tel_table.sort(TELESCOPE_EVENT_KEYS)
            direction_is_valid = ~np.isnan(
                direction_tel_table[f"{self.prefixes['cameradirection']}_tel_az"].data,
                dtype=bool,
            )
            direction_tel_table.add_column(
                direction_is_valid,
                name=f"{self.prefixes['cameradirection']}_tel_is_valid",
            )
            # Add the default values and meta data to the table
            add_defaults_and_meta(
                direction_tel_table,
                ReconstructedGeometryContainer,
                prefix=self.prefixes["cameradirection"],
                add_tel_prefix=True,
            )
            # Save the prediction to the output file
            if self.dl2_telescope:
                write_table(
                    direction_tel_table,
                    self._output_target,
                    f"{DL2_TEL_GEOMETRY_GROUP}/{self.prefixes['cameradirection']}/tel_{self.tel_id:03d}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_TEL_GEOMETRY_GROUP}/{self.prefixes['cameradirection']}/tel_{self.tel_id:03d}",
                )
            # Write the mono telescope prediction to the subarray prediction table
            if self.dl2_subarray:
                direction_subarray_table = direction_tel_table.copy()
                direction_subarray_table.remove_column("tel_id")
                for colname in direction_subarray_table.colnames:
                    if "_tel_" in colname:
                        direction_subarray_table.rename_column(
                            colname, colname.replace("_tel", "")
                        )
                direction_subarray_table.add_column(
                    direction_is_valid[:, np.newaxis],
                    name=f"{self.prefixes['cameradirection']}_telescopes",
                )
                # Save the prediction to the output file
                write_table(
                    direction_subarray_table,
                    self._output_target,
                    f"{DL2_SUBARRAY_GEOMETRY_GROUP}/{self.prefixes['cameradirection']}",
                    overwrite=self.overwrite,
                )
                self.log.info(
                    "DL2 prediction data was stored in '%s' under '%s'",
                    self.output_path,
                    f"{DL2_SUBARRAY_GEOMETRY_GROUP}/{self.prefixes['cameradirection']}",
                )
            self._write_dl2_event_statistics("cameradirection")
            # Adding the feature vectors for the arrival direction regression
            if self.dl1_features and direction_fvs is not None:
                is_valid_col = ~np.isnan(np.min(direction_fvs, axis=1), dtype=bool)
                feature_vector_table.add_column(
                    direction_fvs,
                    name=f"{self.prefixes['all']}_tel_geometry_feature_vectors",
                )
                if nonexample_identifiers is not None:
                    fvs_columns_list.append(
                        f"{self.prefixes['all']}_tel_geometry_feature_vectors"
                    )
                    fvs_shapes_list.append(
                        (
                            len(nonexample_identifiers),
                            direction_fvs.shape[1],
                        )
                    )
        # Produce output table with NaNs for missing predictions
        if self.dl1_features and fvs_columns_list:
            if nonexample_identifiers is not None and len(nonexample_identifiers) > 0:
                nan_table = self._create_nan_table(
                    nonexample_identifiers,
                    columns=fvs_columns_list,
                    shapes=fvs_shapes_list,
                )
                feature_vector_table = vstack([feature_vector_table, nan_table])
                is_valid_col = np.concatenate(
                    (
                        is_valid_col,
                        np.zeros(len(nonexample_identifiers), dtype=bool),
                    )
                )
            # Add is_valid column to the feature vector table
            feature_vector_table.add_column(
                is_valid_col,
                name=f"{self.prefixes['all']}_tel_is_valid",
            )
            feature_vector_table.sort(TELESCOPE_EVENT_KEYS)
            # Save the prediction to the output file
            write_table(
                feature_vector_table,
                self._output_target,
                f"{DL1_TEL_GROUP}/features/{self.prefixes['all']}/tel_{self.tel_id:03d}",
                overwrite=self.overwrite,
            )
            self.log.info(
                "DL1 feature vectors was stored in '%s' under '%s'",
                self.output_path,
                f"{DL1_TEL_GROUP}/features/{self.prefixes['all']}/tel_{self.tel_id:03d}",
            )

    def finish(self):
        """
        Perform final cleanup and save metadata after the core logic completes.

        This method writes CTAO product metadata and output provenance to the
        output file, finalizes tables, and ensures all file handlers are safely closed.
        """
        self._write_product_metadata()
        self._close_io_handles()
        output_role = (
            "DL2/Event" if (self.dl2_subarray or self.dl2_telescope) else "DL1/Event"
        )
        Provenance().add_output_file(self.output_path, role=output_role)
        self.log.info("Tool is shutting down")

    def _write_dl2_event_statistics(self, reco_task):
        """Store quality-query statistics for ``reco_task`` in the output file."""
        stats_path = f"{DL2_EVENT_STATISTICS_GROUP}/{self.prefixes[reco_task]}"
        written = getattr(self, "_written_stats_paths", None)
        if written is not None and stats_path in written:
            return
        write_table(
            self.quality_query.to_table(functions=True),
            self._output_target,
            stats_path,
            overwrite=self.overwrite,
        )
        if written is not None:
            written.add(stats_path)
        self.log.info(
            "DL2 service telescope event statistics data was stored in '%s' under '%s'",
            self.output_path,
            stats_path,
        )

    def _get_data_levels(self, h5_file) -> list[DataLevel]:
        """Return the ctapipe data levels present in the output HDF5 file."""
        data_levels = []
        if DL1_TEL_IMAGES_GROUP in h5_file.root:
            data_levels.append(DataLevel.DL1_IMAGES)
        if DL1_TEL_PARAMETERS_GROUP in h5_file.root:
            data_levels.append(DataLevel.DL1_PARAMETERS)
        if (self.dl2_subarray and DL2_SUBARRAY_GROUP in h5_file.root) or (
            self.dl2_telescope and DL2_TEL_GROUP in h5_file.root
        ):
            data_levels.append(DataLevel.DL2)
        if not data_levels:
            raise ValueError(f"No data levels found in output file {self.output_path}")
        return data_levels

    def _get_processing_sublevel(self, h5_file) -> dp.ProcessingSublevel | None:
        """Return the CTAO processing-sublevel flags present in the output file."""
        sublevel = dp.ProcessingSublevel(0)
        if DL1_TEL_IMAGES_GROUP in h5_file.root:
            sublevel |= dp.ProcessingSublevel.IMAGES
        if DL1_TEL_PARAMETERS_GROUP in h5_file.root:
            sublevel |= dp.ProcessingSublevel.PARAMETERS
        dl2_sublevels = (
            (
                dp.ProcessingSublevel.GEOMETRY,
                DL2_SUBARRAY_GEOMETRY_GROUP,
                DL2_TEL_GEOMETRY_GROUP,
            ),
            (
                dp.ProcessingSublevel.ENERGY,
                DL2_SUBARRAY_ENERGY_GROUP,
                DL2_TEL_ENERGY_GROUP,
            ),
            (
                dp.ProcessingSublevel.GAMMANESS,
                DL2_SUBARRAY_PARTICLETYPE_GROUP,
                DL2_TEL_PARTICLETYPE_GROUP,
            ),
        )
        for sublevel_flag, subarray_group, telescope_group in dl2_sublevels:
            has_subarray = self.dl2_subarray and subarray_group in h5_file.root
            has_telescope = self.dl2_telescope and telescope_group in h5_file.root
            if has_subarray or has_telescope:
                sublevel |= sublevel_flag
        return sublevel or None

    def _get_subarray_location_and_site(
        self,
    ) -> tuple[dp.GeodeticEarthLocation | None, SiteID | None]:
        """Extract CTAO geodetic location and site ID from ``self.subarray``."""
        location = self.subarray.reference_location
        if location is None:
            return None, None
        lon = location.lon.to(u.deg)
        lat = location.lat.to(u.deg)
        height = location.height.to(u.m)
        if not np.all(np.isfinite([lon.value, lat.value, height.value])):
            return None, None
        if np.isclose(lon.value, 0.0, rtol=0.0, atol=1e-10) and np.isclose(
            lat.value, 0.0, rtol=0.0, atol=1e-10
        ):
            return None, None
        geodetic_location = dp.GeodeticEarthLocation(
            longitude=lon,
            latitude=lat,
            height=height,
        )
        site_id = SiteID.CTAO_NORTH if lat.value > 0 else SiteID.CTAO_SOUTH
        return geodetic_location, site_id

    def _build_activity_metadata(self, creation_time: Time) -> dp.Activity:
        """Build CTAO Activity metadata for the current CTLearn execution."""
        try:
            repo_url = get_repository_url()
        except LookupError:
            repo_url = "https://github.com/ctlearn-project/ctlearn"
        software = dp.Software(
            name="ctlearn",
            version=ctlearn_version,
            url=repo_url,
        )
        current_activity = Provenance().current_activity
        if current_activity is not None:
            activity = activity_from_provenance(current_activity)
            activity.name = self.name
            activity.software = software
            return activity
        return dp.Activity(
            process=dp.ObservatoryProcess.DATA_PROCESSING,
            name=self.name,
            id=uuid.uuid4(),
            start=getattr(self, "activity_start_time", creation_time),
            end=creation_time,
            software=software,
            configuration_id="",
        )

    def _write_product_metadata(self):
        """Construct and write CTAO ProductMetadata to the output HDF5 file."""
        creation_time = Time.now()
        activity = self._build_activity_metadata(creation_time)
        geodetic_location, site_id = self._get_subarray_location_and_site()
        obs_ids = getattr(self, "obs_ids", None)
        obs_id = int(obs_ids[0]) if obs_ids is not None and len(obs_ids) == 1 else None
        is_single_tel = len(self.subarray.tel_ids) == 1
        single_tel_id = int(self.subarray.tel_ids[0]) if is_single_tel else None

        try:
            base_metadata = read_ctao_metadata(self._input_target)
        except (OSError, ValueError, KeyError, ValidationError):
            base_metadata = None

        out_h5 = getattr(self, "_output_h5", None)
        h5_ctx = (
            contextlib.nullcontext(out_h5)
            if out_h5 is not None and getattr(out_h5, "isopen", False)
            else tables.open_file(self.output_path, mode="r+")
        )
        with h5_ctx as h5_file:
            data_level = to_ctao_data_level(self._get_data_levels(h5_file))
            sublevel_id = self._get_processing_sublevel(h5_file)

            if base_metadata is not None:
                product = base_metadata.model_copy(deep=True)
                product.creation_time = creation_time
                product.data.level = data_level
                product.instance.id = uuid.uuid4()
                product.instance.obs_id = obs_id
                product.instance.sublevel_id = sublevel_id
                if product.instance.site_id is None and site_id is not None:
                    product.instance.site_id = site_id
                if product.instance.ae_class is None and is_single_tel:
                    product.instance.ae_class = dp.ArrayElementClass.TEL
                    product.instance.ae_id = single_tel_id
                if geodetic_location is not None:
                    if product.observation is None:
                        product.observation = dp.Observation(location=geodetic_location)
                    elif product.observation.location is None:
                        product.observation = product.observation.model_copy(
                            update={"location": geodetic_location}
                        )
                product.activity = activity
                product = dp.Product.model_validate(product.model_dump(mode="python"))
            else:
                is_simulation = getattr(self, "_is_input_simulation", False)
                product = dp.Product(
                    description=f"LST-1 {data_level.value} data product",
                    creation_time=creation_time,
                    data=dp.ProductType(
                        level=data_level,
                        division=dp.DataDivision.EVENT,
                        association=dp.DataAssociation.SUBARRAY,
                        type=(
                            dp.DataType.OBSERVATION_SIM
                            if is_simulation
                            else dp.DataType.OBSERVATION
                        ),
                    ),
                    instance=dp.InstanceIdentifier(
                        id=uuid.uuid4(),
                        obs_id=obs_id,
                        sublevel_id=sublevel_id,
                        facility_name=(
                            dp.FacilityName.SIMULATED_CTAO
                            if is_simulation
                            else dp.FacilityName.CTAO
                        ),
                        site_id=site_id,
                        ae_class=(dp.ArrayElementClass.TEL if is_single_tel else None),
                        ae_id=single_tel_id,
                    ),
                    curation=dp.Curation(),
                    model=dp.DataModel(
                        name="ctapipe",
                        version=DATA_MODEL_VERSION,
                        url=None,
                    ),
                    contact=Contact().to_model(),
                    activity=activity,
                    observation=(
                        dp.Observation(location=geodetic_location)
                        if geodetic_location is not None
                        else None
                    ),
                )

            write_product_metadata_hdf5(
                product=product,
                h5file=h5_file,
                remove_legacy=True,
            )

    def _effective_macro_chunk_size(self):
        """Return macro-block size aligned to ``batch_size`` when appropriate."""
        if self.io_chunk_size <= self.batch_size:
            return self.batch_size
        if self.io_chunk_size % self.batch_size == 0:
            return self.io_chunk_size
        step = (
            (self.io_chunk_size + self.batch_size - 1) // self.batch_size
        ) * self.batch_size
        return step

    def _allocate_output_buffers(self, n_events):
        """Pre-allocate prediction accumulator arrays sized to ``n_events``."""
        outputs = {}
        if self.load_type_model_from is not None:
            outputs["type"] = np.empty(n_events, dtype=np.float32)
        if self.load_energy_model_from is not None:
            outputs["energy"] = np.empty(n_events, dtype=np.float32)
        if self.load_cameradirection_model_from is not None:
            outputs["cam_x"] = np.empty(n_events, dtype=np.float32)
            outputs["cam_y"] = np.empty(n_events, dtype=np.float32)
        return outputs

    def _predict_fast_macro_blocks(self, parameter_table):
        """Read image table in one sequential pass, vectorize mapping, and predict."""
        param_eids = np.asarray(parameter_table["event_id"].data)
        param_tel_az = np.asarray(parameter_table["tel_az"].data)
        param_tel_alt = np.asarray(parameter_table["tel_alt"].data)
        param_trig_mjd = np.asarray(parameter_table["time"].mjd)
        n_alloc = len(param_eids)
        outputs = self._allocate_output_buffers(n_alloc)
        if n_alloc == 0:
            empty = np.empty(0, dtype=np.float32)
            return np.empty(0, dtype=param_eids.dtype), empty, empty, empty, outputs

        valid_event_ids = np.empty(n_alloc, dtype=param_eids.dtype)
        tel_azimuth = np.empty(n_alloc, dtype=param_tel_az.dtype)
        tel_altitude = np.empty(n_alloc, dtype=param_tel_alt.dtype)
        trigger_time = np.empty(n_alloc, dtype=param_trig_mjd.dtype)
        capacity = n_alloc

        def _resize_1d(arr, new_cap):
            grown = np.empty(new_cap, dtype=arr.dtype)
            grown[: len(arr)] = arr
            return grown

        def _ensure_capacity(needed):
            nonlocal capacity, valid_event_ids, tel_azimuth, tel_altitude, trigger_time
            if needed <= capacity:
                return
            new_cap = max(needed, capacity * 2)
            valid_event_ids = _resize_1d(valid_event_ids, new_cap)
            tel_azimuth = _resize_1d(tel_azimuth, new_cap)
            tel_altitude = _resize_1d(tel_altitude, new_cap)
            trigger_time = _resize_1d(trigger_time, new_cap)
            for key, arr in list(outputs.items()):
                grown = np.empty((new_cap,) + arr.shape[1:], dtype=arr.dtype)
                grown[:capacity] = arr
                outputs[key] = grown
            capacity = new_cap

        req_cols = required_image_columns(self.channels)
        macro_size = self._effective_macro_chunk_size()
        n_pixels = self.subarray.tel[self.tel_id].camera.geometry.n_pixels
        n_channels = len(self.channels)
        img_shape = self.image_mapper.image_shape
        use_custom_predict_batch = self._has_custom_predict_batch()
        output_channels_first = (
            self.framework_type == FrameworkType.PYTORCH
            and not use_custom_predict_batch
        )

        buf_cap = macro_size
        unmapped_buf = np.empty((buf_cap, n_channels, n_pixels), dtype=np.float32)
        mapped_shape = (
            (buf_cap, n_channels, img_shape, img_shape)
            if output_channels_first
            else (buf_cap, img_shape, img_shape, n_channels)
        )
        mapped_buf = np.empty(mapped_shape, dtype=np.float32)

        write_pos = 0
        for param_idx, col_data in iter_lst1_single_pass_blocks(
            self.input_url,
            self.image_table_path,
            param_eids,
            req_cols,
            io_chunk_size=macro_size,
            prefetch=self.prefetch,
            h5_file=getattr(self, "_input_h5", None),
        ):
            n_chunk = len(param_idx)
            end_pos = write_pos + n_chunk
            _ensure_capacity(end_pos)

            valid_event_ids[write_pos:end_pos] = param_eids[param_idx]
            tel_azimuth[write_pos:end_pos] = param_tel_az[param_idx]
            tel_altitude[write_pos:end_pos] = param_tel_alt[param_idx]
            trigger_time[write_pos:end_pos] = param_trig_mjd[param_idx]

            if n_chunk > buf_cap:
                buf_cap = n_chunk
                unmapped_buf = np.empty(
                    (buf_cap, n_channels, n_pixels), dtype=np.float32
                )
                mapped_buf = np.empty(
                    (buf_cap, n_channels, img_shape, img_shape)
                    if output_channels_first
                    else (buf_cap, img_shape, img_shape, n_channels),
                    dtype=np.float32,
                )

            unmapped = get_unmapped_images_batch(
                col_data.get("image"),
                col_data.get("image_mask"),
                col_data.get("peak_time"),
                self.channels,
                self.transforms,
                channels_first=True,
                out=unmapped_buf[:n_chunk],
            )
            col_data.clear()
            mapped = self.fast_image_mapper.map_batch(
                unmapped,
                input_channels_first=True,
                output_channels_first=output_channels_first,
                out=mapped_buf[:n_chunk],
            )
            for b_start in range(0, n_chunk, self.batch_size):
                b_end = min(b_start + self.batch_size, n_chunk)
                out_start = write_pos + b_start
                out_end = write_pos + b_end
                batch_input = mapped[b_start:b_end]
                if use_custom_predict_batch:
                    self._run_legacy_predict_batch(
                        batch_input, out_start, out_end, outputs, capacity
                    )
                else:
                    self._predict_models_batch(
                        batch_input, out_start, out_end, outputs, capacity
                    )
            write_pos = end_pos

        if write_pos < capacity:
            valid_event_ids = valid_event_ids[:write_pos]
            tel_azimuth = tel_azimuth[:write_pos]
            tel_altitude = tel_altitude[:write_pos]
            trigger_time = trigger_time[:write_pos]
            for key in list(outputs.keys()):
                outputs[key] = outputs[key][:write_pos]

        return valid_event_ids, tel_azimuth, tel_altitude, trigger_time, outputs

    def _predict_with_image_quality_fallback(self, parameter_table):
        """Fallback when TableQualityQuery criteria reference image-table columns."""
        from astropy.table import Column

        param_eids = np.asarray(parameter_table["event_id"].data)
        macro_size = self._effective_macro_chunk_size()
        use_custom_predict_batch = self._has_custom_predict_batch()
        output_channels_first = (
            self.framework_type == FrameworkType.PYTORCH
            and not use_custom_predict_batch
        )

        event_ids, tel_az, tel_alt, trig_mjd = [], [], [], []
        type_preds, energy_preds, cam_x_preds, cam_y_preds = [], [], [], []
        type_fvs, energy_fvs, dir_fvs = [], [], []

        input_h5 = getattr(self, "_input_h5", None)
        if input_h5 is not None and getattr(input_h5, "isopen", False):
            img_table = input_h5.get_node(self.image_table_path)
            all_img_cols = tuple(img_table.colnames)
        else:
            with tables.open_file(self.input_url, mode="r") as input_file:
                img_table = input_file.get_node(self.image_table_path)
                all_img_cols = tuple(img_table.colnames)

        for param_idx, col_data in iter_lst1_single_pass_blocks(
            self.input_url,
            self.image_table_path,
            param_eids,
            all_img_cols,
            io_chunk_size=macro_size,
            prefetch=self.prefetch,
            h5_file=input_h5,
        ):
            param_slice = parameter_table[param_idx].copy()
            for colname, col_arr in col_data.items():
                if colname not in param_slice.colnames:
                    param_slice.add_column(Column(col_arr, name=colname))
            mask = self.quality_query.get_table_mask(param_slice)
            if not np.any(mask):
                continue
            sel_param = param_slice[mask]
            event_ids.append(np.asarray(sel_param["event_id"].data))
            tel_az.append(np.asarray(sel_param["tel_az"].data))
            tel_alt.append(np.asarray(sel_param["tel_alt"].data))
            trig_mjd.append(np.asarray(sel_param["time"].mjd))

            unmapped = get_unmapped_images_batch(
                col_data["image"][mask] if "image" in col_data else None,
                col_data["image_mask"][mask] if "image_mask" in col_data else None,
                col_data["peak_time"][mask] if "peak_time" in col_data else None,
                self.channels,
                self.transforms,
                channels_first=True,
            )
            mapped = self.fast_image_mapper.map_batch(
                unmapped,
                input_channels_first=True,
                output_channels_first=output_channels_first,
            )
            n_sub = len(mapped)
            sub_outputs = self._allocate_output_buffers(n_sub)
            for b_start in range(0, n_sub, self.batch_size):
                b_end = min(b_start + self.batch_size, n_sub)
                if use_custom_predict_batch:
                    self._run_legacy_predict_batch(
                        mapped[b_start:b_end], b_start, b_end, sub_outputs, n_sub
                    )
                else:
                    self._predict_models_batch(
                        mapped[b_start:b_end], b_start, b_end, sub_outputs, n_sub
                    )
            if "type" in sub_outputs:
                type_preds.append(sub_outputs["type"])
                if self.dl1_features and "type_fvs" in sub_outputs:
                    type_fvs.append(sub_outputs["type_fvs"])
            if "energy" in sub_outputs:
                energy_preds.append(sub_outputs["energy"])
                if self.dl1_features and "energy_fvs" in sub_outputs:
                    energy_fvs.append(sub_outputs["energy_fvs"])
            if "cam_x" in sub_outputs:
                cam_x_preds.append(sub_outputs["cam_x"])
                cam_y_preds.append(sub_outputs["cam_y"])
                if self.dl1_features and "direction_fvs" in sub_outputs:
                    dir_fvs.append(sub_outputs["direction_fvs"])

        outputs = {}
        if type_preds:
            outputs["type"] = np.concatenate(type_preds)
            if type_fvs:
                outputs["type_fvs"] = np.concatenate(type_fvs, axis=0)
        if energy_preds:
            outputs["energy"] = np.concatenate(energy_preds)
            if energy_fvs:
                outputs["energy_fvs"] = np.concatenate(energy_fvs, axis=0)
        if cam_x_preds:
            outputs["cam_x"] = np.concatenate(cam_x_preds)
            outputs["cam_y"] = np.concatenate(cam_y_preds)
            if dir_fvs:
                outputs["direction_fvs"] = np.concatenate(dir_fvs, axis=0)

        if not event_ids:
            empty = np.empty(0, dtype=np.float32)
            return (
                np.empty(0, dtype=np.int64),
                empty,
                empty,
                empty,
                self._allocate_output_buffers(0),
            )
        return (
            np.concatenate(event_ids),
            np.concatenate(tel_az),
            np.concatenate(tel_alt),
            np.concatenate(trig_mjd),
            outputs,
        )

    def _run_legacy_predict_batch(
        self, batch_input, out_start, out_end, outputs, total_events
    ):
        """Invoke ``self._predict_batch`` when overridden/monkeypatched externally."""
        if self.load_type_model_from is not None:
            fvs, preds = self._predict_batch(
                self.backbone_type, self.head_type, batch_input
            )
            if self.framework_type == FrameworkType.PYTORCH:
                from scipy.special import softmax

                preds = softmax(preds, axis=1)
            outputs["type"][out_start:out_end] = preds[:, 1]
            if self.dl1_features and fvs is not None:
                if "type_fvs" not in outputs:
                    outputs["type_fvs"] = np.empty(
                        (total_events, fvs.shape[1]), dtype=np.float32
                    )
                outputs["type_fvs"][out_start:out_end] = fvs
        if self.load_energy_model_from is not None:
            fvs, preds = self._predict_batch(
                self.backbone_energy, self.head_energy, batch_input
            )
            outputs["energy"][out_start:out_end] = preds[:, 0]
            if self.dl1_features and fvs is not None:
                if "energy_fvs" not in outputs:
                    outputs["energy_fvs"] = np.empty(
                        (total_events, fvs.shape[1]), dtype=np.float32
                    )
                outputs["energy_fvs"][out_start:out_end] = fvs
        if self.load_cameradirection_model_from is not None:
            fvs, preds = self._predict_batch(
                self.backbone_direction, self.head_direction, batch_input
            )
            outputs["cam_x"][out_start:out_end] = preds[:, 0]
            outputs["cam_y"][out_start:out_end] = preds[:, 1]
            if self.dl1_features and fvs is not None:
                if "direction_fvs" not in outputs:
                    outputs["direction_fvs"] = np.empty(
                        (total_events, fvs.shape[1]), dtype=np.float32
                    )
                outputs["direction_fvs"][out_start:out_end] = fvs

    def _resolve_full_model(self, backbone):
        """Resolve the full callable model from ``backbone`` across worker cache hits."""
        if backbone is None:
            return None
        full_model = getattr(self, "_loaded_full_models", {}).get(id(backbone))
        if full_model is not None:
            return full_model
        return _FULL_MODELS_BY_BACKBONE.get(backbone)

    def _has_custom_predict_batch(self):
        """Return True when a caller subclassed or monkeypatched ``_predict_batch``."""
        return (
            getattr(self._predict_batch, "__func__", None) is not _DEFAULT_PREDICT_BATCH
        )

    def _predict_models_batch(
        self, batch_input, out_start, out_end, outputs, total_events
    ):
        """Execute all active models on one batch without redundant copies or splits."""
        if self.framework_type == FrameworkType.KERAS:

            def _keras_extract(val, task_name):
                if isinstance(val, dict):
                    if task_name in val:
                        val = val[task_name]
                    else:
                        val = next(iter(val.values()))
                return np.asarray(val)

            if self.load_type_model_from is not None:
                if self.dl1_features:
                    fvs = np.asarray(self.backbone_type.predict_on_batch(batch_input))
                    preds = _keras_extract(self.head_type.predict_on_batch(fvs), "type")
                    if "type_fvs" not in outputs:
                        outputs["type_fvs"] = np.empty(
                            (total_events, fvs.shape[1]), dtype=np.float32
                        )
                    outputs["type_fvs"][out_start:out_end] = fvs
                else:
                    full_model = (
                        self.model_type
                        or self._resolve_full_model(self.backbone_type)
                        or self.backbone_type
                    )
                    preds = _keras_extract(
                        full_model.predict_on_batch(batch_input), "type"
                    )
                outputs["type"][out_start:out_end] = preds[:, 1]

            if self.load_energy_model_from is not None:
                if self.dl1_features:
                    fvs = np.asarray(self.backbone_energy.predict_on_batch(batch_input))
                    preds = _keras_extract(
                        self.head_energy.predict_on_batch(fvs), "energy"
                    )
                    if "energy_fvs" not in outputs:
                        outputs["energy_fvs"] = np.empty(
                            (total_events, fvs.shape[1]), dtype=np.float32
                        )
                    outputs["energy_fvs"][out_start:out_end] = fvs
                else:
                    full_model = (
                        self.model_energy
                        or self._resolve_full_model(self.backbone_energy)
                        or self.backbone_energy
                    )
                    preds = _keras_extract(
                        full_model.predict_on_batch(batch_input), "energy"
                    )
                outputs["energy"][out_start:out_end] = preds[:, 0]

            if self.load_cameradirection_model_from is not None:
                if self.dl1_features:
                    fvs = np.asarray(
                        self.backbone_direction.predict_on_batch(batch_input)
                    )
                    preds = _keras_extract(
                        self.head_direction.predict_on_batch(fvs), "cameradirection"
                    )
                    if "direction_fvs" not in outputs:
                        outputs["direction_fvs"] = np.empty(
                            (total_events, fvs.shape[1]), dtype=np.float32
                        )
                    outputs["direction_fvs"][out_start:out_end] = fvs
                else:
                    full_model = (
                        self.model_direction
                        or self._resolve_full_model(self.backbone_direction)
                        or self.backbone_direction
                    )
                    preds = _keras_extract(
                        full_model.predict_on_batch(batch_input), "cameradirection"
                    )
                outputs["cam_x"][out_start:out_end] = preds[:, 0]
                outputs["cam_y"][out_start:out_end] = preds[:, 1]
            return

        if self.framework_type == FrameworkType.PYTORCH:
            import torch

            tensor_data = torch.from_numpy(batch_input)
            if tensor_data.dtype != torch.float32:
                tensor_data = tensor_data.float()
            if self.device.type != "cpu":
                if tensor_data.ndim == 4:
                    tensor_data = tensor_data.to(
                        self.device,
                        memory_format=torch.contiguous_format,
                        non_blocking=True,
                    )
                else:
                    tensor_data = tensor_data.contiguous().to(
                        self.device, non_blocking=True
                    )
            elif tensor_data.ndim == 4 and not tensor_data.is_contiguous():
                tensor_data = tensor_data.contiguous()

            def _extract_pytorch_outputs(model_out, task_name):
                if isinstance(model_out, tuple) and len(model_out) == 2:
                    preds, fvs = model_out
                else:
                    preds, fvs = model_out, None
                if isinstance(preds, dict):
                    if task_name in preds:
                        preds = preds[task_name]
                    else:
                        preds = next(iter(preds.values()))
                return preds, fvs

            with torch.inference_mode():
                if self.load_type_model_from is not None:
                    type_model = (
                        self.model_type
                        or self._resolve_full_model(self.backbone_type)
                        or self.backbone_type
                    )
                    preds, fvs = _extract_pytorch_outputs(
                        type_model(tensor_data), "type"
                    )
                    probs = torch.softmax(preds, dim=1)[:, 1].cpu().numpy()
                    outputs["type"][out_start:out_end] = probs
                    if self.dl1_features and fvs is not None:
                        fvs_np = fvs.cpu().numpy()
                        if "type_fvs" not in outputs:
                            outputs["type_fvs"] = np.empty(
                                (total_events, fvs_np.shape[1]), dtype=np.float32
                            )
                        outputs["type_fvs"][out_start:out_end] = fvs_np

                if self.load_energy_model_from is not None:
                    energy_model = (
                        self.model_energy
                        or self._resolve_full_model(self.backbone_energy)
                        or self.backbone_energy
                    )
                    preds, fvs = _extract_pytorch_outputs(
                        energy_model(tensor_data), "energy"
                    )
                    outputs["energy"][out_start:out_end] = preds[:, 0].cpu().numpy()
                    if self.dl1_features and fvs is not None:
                        fvs_np = fvs.cpu().numpy()
                        if "energy_fvs" not in outputs:
                            outputs["energy_fvs"] = np.empty(
                                (total_events, fvs_np.shape[1]), dtype=np.float32
                            )
                        outputs["energy_fvs"][out_start:out_end] = fvs_np

                if self.load_cameradirection_model_from is not None:
                    direction_model = (
                        self.model_direction
                        or self._resolve_full_model(self.backbone_direction)
                        or self.backbone_direction
                    )
                    preds, fvs = _extract_pytorch_outputs(
                        direction_model(tensor_data), "cameradirection"
                    )
                    preds_np = preds.cpu().numpy()
                    outputs["cam_x"][out_start:out_end] = preds_np[:, 0]
                    outputs["cam_y"][out_start:out_end] = preds_np[:, 1]
                    if self.dl1_features and fvs is not None:
                        fvs_np = fvs.cpu().numpy()
                        if "direction_fvs" not in outputs:
                            outputs["direction_fvs"] = np.empty(
                                (total_events, fvs_np.shape[1]), dtype=np.float32
                            )
                        outputs["direction_fvs"][out_start:out_end] = fvs_np

    def _predict_batch(self, backbone, head, input_data):
        """
        Run batch inference through a backbone and head model using Keras or PyTorch.

        Dispatches model execution based on ``self.framework_type``. For PyTorch,
        converts input data to Tensors, transposes to channels-first format (NCHW),
        places inputs on the targeted device, runs inference without gradient tracking
        (``torch.no_grad()``), and returns NumPy outputs on CPU.

        Parameters
        ----------
        backbone : keras.Model or torch.nn.Module
            The feature extractor network that processes raw input data into
            feature representations.
        head : keras.Model or torch.nn.Module or None
            The task-specific head network that computes final predictions
            from feature vectors, or ``None`` if ``backbone`` is the full model.
        input_data : np.ndarray
            Batch of image data following the Keras convention.

        Returns
        -------
        fvs : np.ndarray or None
            Extracted feature vectors for the batch when ``dl1_features`` is enabled.
        preds : np.ndarray
            Model output predictions for the batch.
        """
        if self.framework_type == FrameworkType.KERAS:
            if head is None:
                full_model = self._resolve_full_model(backbone) or backbone
                preds = full_model.predict_on_batch(input_data)
                if isinstance(preds, dict):
                    preds = next(iter(preds.values()))
                return None, np.asarray(preds)
            fvs = backbone.predict_on_batch(input_data)
            preds = head.predict_on_batch(fvs)
            return fvs, preds
        if self.framework_type == FrameworkType.PYTORCH:
            import torch

            tensor_data = torch.from_numpy(input_data).float()
            # Convert Channels-Last (N, H, W, C) to Channels-First (N, C, H, W)
            if tensor_data.ndim == 4:
                tensor_data = tensor_data.permute(0, 3, 1, 2).contiguous()
            tensor_data = tensor_data.to(self.device)

            def _to_numpy(val):
                """
                Convert Astropy columns or arrays to native NumPy format for prediction.
                """
                if isinstance(val, dict):
                    # Extract the tensor value from the dictionary (e.g., {'energy': tensor(...)})
                    val = next(iter(val.values()))
                if isinstance(val, torch.Tensor):
                    return val.cpu().numpy()
                return np.asarray(val)

            with torch.inference_mode():
                if head is None:
                    full_model = self._resolve_full_model(backbone) or backbone
                    out = full_model(tensor_data)
                    if isinstance(out, tuple) and len(out) == 2:
                        preds, fvs = out
                        fvs_np = fvs.cpu().numpy() if self.dl1_features else None
                        return fvs_np, _to_numpy(preds)
                    return None, _to_numpy(out)
                fvs = backbone(tensor_data)
                preds = head(fvs)
                fvs_np = fvs.cpu().numpy() if self.dl1_features else None
                return fvs_np, _to_numpy(preds)

    def _load_model(self, path):
        """
        Load a trained model and extract its input shape, backbone, and head.

        Supports both Keras and PyTorch frameworks based on ``self.framework_type``.
        For PyTorch models, the model is set to evaluation mode (``.eval()``) and its
        ``backbone`` and ``head`` submodules are extracted when available.

        Parameters
        ----------
        path : str, pathlib.Path, or None
            Path to the saved model file. If ``None``, the function immediately returns ``None`` elements.

        Returns
        -------
        input_shape : tuple of int or None
            Input feature tensor shape (excluding batch dimension), or ``None`` if ``path``
            is ``None`` or framework is PyTorch.
        backbone : keras.Model, torch.nn.Module, or None
            Feature extraction backbone of the model, or ``None`` if ``path`` is ``None``.
        head : keras.Model, torch.nn.Module, or None
            Output prediction head of the model, or ``None`` if ``path`` is ``None`` or
            when ``dl1_features`` is ``False``.

        Raises
        ------
        TypeError
            If the loaded PyTorch object is not an instance of ``torch.nn.Module``
            (e.g., when a ``state_dict`` is loaded instead of the full model).
        """
        if path is None:
            return None, None, None
        self.log.info("Loading the model from %s.", path)
        if not hasattr(self, "_loaded_full_models"):
            self._loaded_full_models = {}

        def _split_keras_model(model):
            """Split the Keras model into backbone and head."""
            import keras

            # Get the backbone model which is the second layer of the model
            backbone = model.get_layer(index=1)
            # Create a new head model with the same layers as the original model.
            # The output of the backbone model is the input of the head model.
            backbone_output_shape = keras.Input(model.layers[2].input.shape[1:])
            x = backbone_output_shape
            for layer in model.layers[2:]:
                x = layer(x)
            head = keras.Model(inputs=backbone_output_shape, outputs=x)
            return backbone, head

        if self.framework_type == FrameworkType.KERAS:
            import keras

            model = keras.saving.load_model(path)
            input_shape = model.input_shape[1:]
            backbone, head = _split_keras_model(model)
            self._loaded_full_models[id(backbone)] = model
            _FULL_MODELS_BY_BACKBONE[backbone] = model
            return input_shape, backbone, head
        if self.framework_type == FrameworkType.PYTORCH:
            import torch
            from torch import nn

            model = torch.load(path, map_location=self.device, weights_only=False)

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
                    f"Expected a PyTorch 'nn.Module' object at '{path}', "
                    f"but got '{type(model).__name__}'. "
                    "Ensure the model was saved via 'torch.save(model, path)' "
                    "rather than 'torch.save(model.state_dict(), path)'."
                )
            model.eval()

            full_model = nn.DataParallel(model) if self.num_devices > 1 else model
            if hasattr(model, "backbone") and hasattr(model, "head"):
                backbone, head = model.backbone, model.head
                if self.num_devices > 1:
                    backbone = nn.DataParallel(backbone)
                    head = nn.DataParallel(head)
            else:
                backbone, head = model, None
            self._loaded_full_models[id(backbone)] = full_model
            _FULL_MODELS_BY_BACKBONE[backbone] = full_model

            return None, backbone, head

    def _create_nan_table(self, nonexample_identifiers, columns, shapes):
        """
        Create a table with NaNs for missing predictions.

        This method creates a table with NaNs for missing predictions for the non-example identifiers.

        Parameters:
        -----------
        nonexample_identifiers : astropy.table.Table
            Table containing the non-example identifiers.
        columns : list of str
            List of column names to create in the table.
        shapes : list of shapes
            List of shapes for the columns to create in the table.

        Returns:
        --------
        nan_table : astropy.table.Table
            Table containing NaNs for missing predictions.
        """
        # Create a table with NaNs for missing predictions
        nan_table = nonexample_identifiers.copy()
        for column_name, shape in zip(columns, shapes):
            nan_table.add_column(np.full(shape, np.nan), name=column_name)
        return nan_table


_DEFAULT_PREDICT_BATCH = LST1PredictionTool._predict_batch


def main():
    """
    Main entry point for the command-line tool.

    This function instantiates the Tool class and invokes its `run()` method,
    which sequentially executes the `setup()`, `start()`, and `finish()` methods.
    """
    # Run the tool
    tool = LST1PredictionTool()
    tool.run()


if __name__ == "__main__":
    main()
