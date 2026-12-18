"""
Base tool to train a ``CTLearnModel``on R1/DL1a data using the ``DLDataReader`` and ``DLDataLoader``.
"""

__all__ = ["LearningRateModifier", "TrainCTLearnModel", "compute_cosine_warmup_lr"]

import json
import math
import shutil
from abc import abstractmethod

import numpy as np
from ctapipe.core import Tool
from ctapipe.core.provenance import json_config_handler
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import (
    Bool,
    CaselessStrEnum,
    ComponentName,
    Dict,
    Float,
    Int,
    List,
    Path,
    Unicode,
    classes_with_traits,
)
from dl1_data_handler.io.reader.base import DLDataReader

from ctlearn import __version__ as ctlearn_version
from ctlearn.core.model import CTLearnModel
from ctlearn.tools.utils import LearningRateModifier, validate_trait_dict

LR_MODIFIER_REQUIRED_KEYS = {
    LearningRateModifier.PLATEAU: {
        "name",
        "factor",
        "patience",
        "min_delta",
        "min_lr",
    },
    LearningRateModifier.COSINE: {
        "name",
        "warmup_epochs",
        "min_lr",
    },
}


def compute_cosine_warmup_lr(
    epoch,
    base_lr,
    total_epochs,
    warmup_epochs=0,
    min_lr=0.0,
):
    """
    Compute learning rate at zero-indexed ``epoch`` for linear warmup + cosine decay.

    Parameters
    ----------
    epoch : int
        Zero-indexed epoch number.
    base_lr : float
        Peak / base learning rate reached after warmup.
    total_epochs : int
        Total planned training epochs (``>= 1``).
    warmup_epochs : int, optional
        Number of initial linear warmup epochs (default: ``0``).
    min_lr : float, optional
        Floor learning rate at warmup start and cosine decay end (default: ``0.0``).

    Returns
    -------
    float
        Target learning rate for ``epoch``.
    """
    total_epochs = int(total_epochs)
    warmup_epochs = int(warmup_epochs)
    base_lr = float(base_lr)
    min_lr = float(min_lr)
    if total_epochs < 1:
        raise ValueError(f"total_epochs must be >= 1, got {total_epochs}.")
    if warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}.")
    if base_lr < 0.0:
        raise ValueError(f"base_lr must be non-negative, got {base_lr}.")
    if min_lr < 0.0 or min_lr > base_lr:
        raise ValueError(
            f"min_lr must satisfy 0 <= min_lr <= base_lr ({base_lr}), got {min_lr}."
        )
    if total_epochs == 1:
        return base_lr

    if warmup_epochs >= 1 and epoch < warmup_epochs:
        return min_lr + (base_lr - min_lr) * (epoch + 1) / (warmup_epochs + 1)

    decay_steps = max(total_epochs - warmup_epochs - 1, 1)
    progress = min(max((epoch - warmup_epochs) / decay_steps, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class TrainCTLearnModel(Tool):
    """
    Base tool to train a ``~ctlearn.core.model.CTLearnModel`` on R1/DL1a data.

    The tool holds configurations and set up functions.

    """

    input_dir_signal = Path(
        help="Input directory for signal events",
        allow_none=False,
        exists=True,
        directory_ok=True,
        file_ok=False,
    ).tag(config=True)

    file_pattern_signal = List(
        trait=Unicode(),
        default_value=["*.h5"],
        help="List of specific file pattern for matching files in ``input_dir_signal``",
    ).tag(config=True)

    input_dir_background = Path(
        default_value=None,
        help="Input directory for background events",
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=False,
    ).tag(config=True)

    file_pattern_background = List(
        trait=Unicode(),
        default_value=["*.h5"],
        help="List of specific file pattern for matching files in ``input_dir_background``",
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
        allow_none=True,
        help=(
            "Set whether to sort the telescope images by intensity in the data loader. "
            "Requires DLDataReader mode to be ``stereo``."
        ),
    ).tag(config=True)

    model_type = CaselessStrEnum(
        ["SingleCNN", "ResNet", "DualBackboneResNet", "LoadedModel"],
        default_value="ResNet",
        allow_none=False,
        help=(
            "Model type to be used in the Keras or PyTorch framework. "
            "The framework is determined by the inherited tools being used."
        ),
    ).tag(config=True)

    output_dir = Path(
        exits=False,
        default_value=None,
        allow_none=False,
        directory_ok=True,
        file_ok=False,
        help="Output directory for the trained reconstructor.",
    ).tag(config=True)

    reco_tasks = List(
        trait=CaselessStrEnum(["type", "energy", "cameradirection", "skydirection"]),
        allow_none=False,
        help=(
            "List of reconstruction tasks to perform. "
            "'type': classification of the primary particle type; "
            "'energy': regression of the primary particle energy; "
            "'cameradirection': reconstruction of the primary particle arrival direction in camera coordinates; "
            "'skydirection': reconstruction of the primary particle arrival direction in sky coordinates."
        ),
    ).tag(config=True)

    n_epochs = Int(
        default_value=10,
        allow_none=False,
        help="Number of epochs to train the neural network.",
    ).tag(config=True)

    batch_size = Int(
        default_value=64,
        allow_none=False,
        help="Size of the batch to train the neural network.",
    ).tag(config=True)

    validation_split = Float(
        default_value=0.1,
        help="Fraction of the data to use for validation",
        min=0.01,
        max=0.99,
    ).tag(config=True)

    optimizer = Dict(
        default_value={
            "name": "Adam",
            "base_learning_rate": 0.0001,
            "adam_epsilon": 1.0e-8,
        },
        help=(
            "Optimizer to use for training. Supported names include 'Adam', 'AdamW' "
            "(additionally requiring 'weight_decay'), 'RMSProp', 'SGD', and 'Adadelta'. "
            "E.g. {'name': 'Adam', 'base_learning_rate': 0.0001, 'adam_epsilon': 1.0e-8} "
            "or {'name': 'AdamW', 'base_learning_rate': 0.0003, 'weight_decay': 0.01}."
        ),
    ).tag(config=True)

    random_seed = Int(
        default_value=0,
        help=(
            "Random seed for shuffling the data "
            "before the training/validation split "
            "and after the end of an epoch."
        ),
    ).tag(config=True)

    save_best_validation_only = Bool(
        default_value=True,
        allow_none=False,
        help="Set whether to save the best validation checkpoint only.",
    ).tag(config=True)

    lr_reducing = Dict(
        default_value={
            "name": LearningRateModifier.PLATEAU.value,
            "factor": 0.5,
            "patience": 5,
            "min_delta": 0.01,
            "min_lr": 0.000001,
        },
        allow_none=True,
        help=(
            "Learning rate modifier configuration for the Keras callback or PyTorch "
            "scheduler. Requires 'name' set to a LearningRateModifier value "
            "('plateau' or 'cosine') and all keys required for that modifier "
            "(no implicit defaults): {'name': 'plateau', 'factor': 0.5, 'patience': 5, "
            "'min_delta': 0.01, 'min_lr': 1e-6} or {'name': 'cosine', "
            "'warmup_epochs': 1, 'min_lr': 1e-6}. Set to None to disable learning "
            "rate modification."
        ),
    ).tag(config=True)

    early_stopping = Dict(
        default_value=None,
        allow_none=True,
        help=(
            "Early stopping parameters for the Keras callback or the PyTorch scheduler. "
            "E.g. {'monitor': 'val_loss', 'patience': 4, 'verbose': 1, 'restore_best_weights': True}. "
        ),
    ).tag(config=True)

    events_per_epoch = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Optional number of training events to sample per epoch without replacement "
            "instead of sweeping the full training set every epoch."
        ),
    ).tag(config=True)

    max_val_events = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Optional cap on the number of validation events evaluated at the end of "
            "each epoch."
        ),
    ).tag(config=True)

    gradient_clip_norm = Float(
        default_value=None,
        allow_none=True,
        help="Optional global gradient L2 norm clipping threshold (> 0).",
    ).tag(config=True)

    csv_summary_path = Path(
        default_value=None,
        allow_none=True,
        exists=False,
        directory_ok=False,
        file_ok=True,
        help=(
            "Path to additionally save the training summary. Requires a .csv extension. "
            "Summary file is always saved in the output directory. "
        ),
    ).tag(config=True)

    tensorboard_train_log_path = Path(
        default_value=None,
        allow_none=True,
        exists=False,
        directory_ok=False,
        file_ok=True,
        help=(
            "Path to additionally save the tensorboard training log. "
            "Tensorboard training log is always saved in the output directory. "
            "The filename must contain 'tfevents' for TensorBoard to discover it."
        ),
    ).tag(config=True)

    tensorboard_val_log_path = Path(
        default_value=None,
        allow_none=True,
        exists=False,
        directory_ok=False,
        file_ok=True,
        help=(
            "Path to additionally save the tensorboard validation log. "
            "Tensorboard validation log is always saved in the output directory. "
            "The filename must contain 'tfevents' for TensorBoard to discover it."
        ),
    ).tag(config=True)

    aliases = {
        "signal": "TrainCTLearnModel.input_dir_signal",
        "background": "TrainCTLearnModel.input_dir_background",
        "pattern-signal": "TrainCTLearnModel.file_pattern_signal",
        "pattern-background": "TrainCTLearnModel.file_pattern_background",
        "reco": "TrainCTLearnModel.reco_tasks",
        "n-epochs": "TrainCTLearnModel.n_epochs",
        "batch-size": "TrainCTLearnModel.batch_size",
        "events-per-epoch": "TrainCTLearnModel.events_per_epoch",
        "max-val-events": "TrainCTLearnModel.max_val_events",
        "random-seed": "TrainCTLearnModel.random_seed",
        "save-best-val": "TrainCTLearnModel.save_best_validation_only",
        "csv-summary": "TrainCTLearnModel.csv_summary_path",
        "tensorboard-train-log": "TrainCTLearnModel.tensorboard_train_log_path",
        "tensorboard-val-log": "TrainCTLearnModel.tensorboard_val_log_path",
        ("o", "output"): "TrainCTLearnModel.output_dir",
    }

    classes = classes_with_traits(CTLearnModel) + classes_with_traits(DLDataReader)

    def setup(self):
        """
        Initialize the tool configuration, validate parameters, and setup data handlers.

        This method is the first part of the tool execution lifecycle. It validates input arguments,
        sets up the configuration dictionary, configures the output file, and prepares the DataReader
        to ensure everything is ready before the core processing begins.
        """
        self.log.info("ctlearn version %s", ctlearn_version)
        for option, path in (
            ("--tensorboard-train-log", self.tensorboard_train_log_path),
            ("--tensorboard-val-log", self.tensorboard_val_log_path),
        ):
            if path is not None and "tfevents" not in path.name:
                raise ToolConfigurationError(
                    f"{option} filename must contain 'tfevents' for TensorBoard "
                    "to discover it."
                )
        # Check if the output directory exists
        if self.output_dir.exists():
            raise ToolConfigurationError(
                f"Output directory {self.output_dir} already exists."
            )
        # Get signal input files
        self.input_url_signal = []
        for signal_pattern in self.file_pattern_signal:
            self.input_url_signal.extend(self.input_dir_signal.glob(signal_pattern))
        if not self.input_url_signal:
            raise ToolConfigurationError(
                f"No signal files found in {self.input_dir_signal} matching pattern(s) {self.file_pattern_signal}."
            )
        # Get bkg input files
        self.input_url_background = []
        if self.input_dir_background is not None:
            for background_pattern in self.file_pattern_background:
                self.input_url_background.extend(
                    self.input_dir_background.glob(background_pattern)
                )
            if not self.input_url_background:
                raise ToolConfigurationError(
                    f"No background files found in {self.input_dir_background} matching pattern(s) {self.file_pattern_background}."
                )
        # Check if at least one reconstruction task is selected
        if not self.reco_tasks:
            raise ToolConfigurationError(
                "No reconstruction task was selected. Specify at least one valid "
                "task with --reco: type, energy, cameradirection, or skydirection."
            )

        # Set up the data reader
        self.log.info("Loading data:")
        self.log.info("For a large dataset, this may take a while...")
        if self.dl1dh_reader_type == "DLFeatureVectorReader":
            raise NotImplementedError(
                "'DLFeatureVectorReader' is not supported in CTLearn yet. "
                "Missing stereo CTLearnModel implementation."
            )
        self.dl1dh_reader = DLDataReader.from_name(
            self.dl1dh_reader_type,
            input_url_signal=sorted(self.input_url_signal),
            input_url_background=sorted(self.input_url_background),
            parent=self,
        )
        self.log.info("Number of events loaded: %s", self.dl1dh_reader.get_n_events())
        if "type" in self.reco_tasks:
            self.log.info(
                "Number of signal events: %d", self.dl1dh_reader.n_signal_events
            )
            self.log.info(
                "Number of background events: %d", self.dl1dh_reader.n_bkg_events
            )
        # Check if the number of events is enough to form a batch
        if self.dl1dh_reader.get_n_events() < self.batch_size:
            raise ValueError(
                f"{self.dl1dh_reader.get_n_events()} events are not enough "
                f"to form a batch of size {self.batch_size}. Reduce the batch size."
            )
        # Check if there are at least two classes in the reader for the particle classification
        if self.dl1dh_reader.class_weight is None and "type" in self.reco_tasks:
            raise ValueError(
                "Classification task selected but less than two classes are present in the data."
            )
        # Check if stereo mode is selected for stacking telescope images
        if self.stack_telescope_images and self.dl1dh_reader.mode == "mono":
            raise ToolConfigurationError(
                "Cannot stack telescope images in mono mode. Use stereo mode for stacking."
            )
        # Check if only one telescope type is selected for stacking telescope images
        if (
            self.stack_telescope_images
            and len(list(self.dl1dh_reader.selected_telescopes)) > 1
        ):
            raise ToolConfigurationError(
                "Cannot stack telescope images from multiple telescope types. Use only one telescope type."
            )
        # Check if sorting by intensity is disabled for stacking telescope images
        if self.stack_telescope_images and self.sort_by_intensity:
            raise ToolConfigurationError(
                "Cannot stack telescope images when sorting by intensity. Disable sorting by intensity."
            )

        # Set up the data loaders for training and validation
        self.indices = list(range(self.dl1dh_reader.get_n_events()))
        # Shuffle the indices before the training/validation split
        np.random.seed(self.random_seed)
        np.random.shuffle(self.indices)
        self.n_validation_examples = int(
            self.validation_split * self.dl1dh_reader.get_n_events()
        )
        self.training_indices = self.indices[self.n_validation_examples :]
        self.validation_indices = self.indices[: self.n_validation_examples]

        if self.events_per_epoch is not None:
            if self.events_per_epoch < 1:
                raise ToolConfigurationError(
                    f"events_per_epoch must be >= 1, got {self.events_per_epoch}."
                )
            if self.events_per_epoch < self.batch_size:
                raise ToolConfigurationError(
                    f"events_per_epoch ({self.events_per_epoch}) must be >= "
                    f"batch_size ({self.batch_size})."
                )
            if self.events_per_epoch > len(self.training_indices):
                self.log.warning(
                    "events_per_epoch (%d) exceeds available training events (%d); "
                    "sampling all %d training events per epoch.",
                    self.events_per_epoch,
                    len(self.training_indices),
                    len(self.training_indices),
                )

        if self.max_val_events is not None:
            if self.max_val_events < 1:
                raise ToolConfigurationError(
                    f"max_val_events must be >= 1, got {self.max_val_events}."
                )
            self.validation_indices = self.validation_indices[: self.max_val_events]

        # Validate the optimizer parameters
        validate_trait_dict(self.optimizer, {"name", "base_learning_rate"})
        self.learning_rate = self.optimizer["base_learning_rate"]
        self.adam_epsilon = self.optimizer.get("adam_epsilon", 1e-8)
        if self.optimizer["name"] == "AdamW":
            validate_trait_dict(
                self.optimizer, {"name", "base_learning_rate", "weight_decay"}
            )
            self.weight_decay = float(self.optimizer["weight_decay"])
            if self.weight_decay < 0.0:
                raise ToolConfigurationError(
                    f"optimizer['weight_decay'] must be >= 0, got {self.weight_decay}."
                )
        else:
            self.weight_decay = None

        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0.0:
            raise ToolConfigurationError(
                f"gradient_clip_norm must be > 0, got {self.gradient_clip_norm}."
            )

        # Learning rate reducing / scheduling callback
        self.lr_modifier = None
        if self.lr_reducing is not None:
            validate_trait_dict(self.lr_reducing, {"name"})
            raw_name = self.lr_reducing["name"]
            if isinstance(raw_name, LearningRateModifier):
                self.lr_modifier = raw_name
            else:
                try:
                    self.lr_modifier = LearningRateModifier(str(raw_name).lower())
                except ValueError as exc:
                    supported = ", ".join(
                        f"'{mod.value}'" for mod in LearningRateModifier
                    )
                    raise ToolConfigurationError(
                        f"Unsupported lr_reducing name '{raw_name}'. "
                        f"Supported values: {supported}."
                    ) from exc

            required_keys = LR_MODIFIER_REQUIRED_KEYS[self.lr_modifier]
            validate_trait_dict(self.lr_reducing, required_keys)
            unknown_keys = set(self.lr_reducing) - required_keys
            if unknown_keys:
                raise ToolConfigurationError(
                    f"Unknown lr_reducing key(s) for '{self.lr_modifier.value}': "
                    f"{sorted(unknown_keys)}."
                )

            if self.lr_modifier is LearningRateModifier.COSINE:
                warmup_epochs = int(self.lr_reducing["warmup_epochs"])
                min_lr = float(self.lr_reducing["min_lr"])
                if warmup_epochs < 0:
                    raise ToolConfigurationError(
                        f"lr_reducing['warmup_epochs'] must be >= 0, got {warmup_epochs}."
                    )
                if min_lr < 0.0 or min_lr > self.learning_rate:
                    raise ToolConfigurationError(
                        f"lr_reducing['min_lr'] ({min_lr}) must satisfy "
                        f"0 <= min_lr <= base_learning_rate ({self.learning_rate})."
                    )

        # Validate the early stopping parameters
        if self.early_stopping is not None:
            validate_trait_dict(
                self.early_stopping,
                ["monitor", "patience", "verbose", "restore_best_weights"],
            )

        # Set up framework-specific training tool
        self.setup_framework()

    @abstractmethod
    def setup_framework(self):
        """This is an abstract method for the setup of the framework-specific training tool."""
        pass  # pragma: no cover

    def finish(self):
        """Finalize the tool execution, copy outputs to custom paths, and write configuration and provenance logs."""
        self._copy_outputs_to_custom_paths()
        self._write_config_file()
        self.log.info("Tool is shutting down")

    def _copy_outputs_to_custom_paths(self):
        """Copy selected outputs to their custom paths."""
        # Copy the trained model to the custom path if selected
        output_dir_model_path = (
            self.output_dir / f"ctlearn_model{self.model_path.suffix}"
        )
        if self.model_path != output_dir_model_path:
            shutil.copy2(output_dir_model_path, self.model_path)
        # Copy the training log to the custom path if selected
        csv_summary = self.output_dir / "training_log.csv"
        if (
            self.csv_summary_path is not None
            and csv_summary.resolve() != self.csv_summary_path.resolve()
        ):
            shutil.copy2(csv_summary, self.csv_summary_path)
        for directory, destination in (
            ("train", self.tensorboard_train_log_path),
            ("validation", self.tensorboard_val_log_path),
        ):
            if destination is None:
                continue
            source_dir = self.output_dir / directory
            event_file = [path for path in source_dir.glob("events.out.tfevents.*")][0]
            if event_file.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(event_file, destination)

    def write_provenance(self):
        """Write the provenance log and a second one in the output directory."""
        provenance_log = self.provenance_log
        destination = self.output_dir / provenance_log.name
        try:
            if provenance_log.resolve() != destination.resolve():
                self.provenance_log = destination
                super().write_provenance()
        finally:
            self.provenance_log = provenance_log
            super().write_provenance()

    def _write_config_file(self):
        """Write the configuration file to the output directory."""
        config_file = self.output_dir / "config.json"
        self.log.info("Writing configuration file to %s", config_file)
        with config_file.open("w") as file:
            json.dump(self.config, file, default=json_config_handler, indent=4)
