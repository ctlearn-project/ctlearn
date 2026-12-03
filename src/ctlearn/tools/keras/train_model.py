"""
Tool to train a Keras-based ``CTLearnModel``on R1/DL1a data using the ``DLDataReader`` and ``DLDataLoader``.
"""

__all__ = ["LoggingModelCheckpoint", "RichProgressCallback", "TrainCTLearnKerasModel"]

import atexit
import os
import time

from ctlearn.cli import (
    TrainingProgress,
    is_debug_mode,
    print_summary_panel,
    run_cli,
    suppress_framework_noise,
)

# Silence TF/Abseil C++ startup chatter before importing TensorFlow or Keras.
suppress_framework_noise(debug=is_debug_mode(None))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from ctapipe.core.tool import ToolConfigurationError  # noqa: E402
from ctapipe.core.traits import Path, classes_with_traits  # noqa: E402
from dl1_data_handler.io.reader.base import DLDataReader  # noqa: E402

import ctlearn.core.keras.model  # noqa: E402, F401  # Register model subclasses.
from ctlearn.core.model import CTLearnModel  # noqa: E402
from ctlearn.io.keras.sequence import KerasSequence  # noqa: E402
from ctlearn.tools.train_model import TrainCTLearnModel  # noqa: E402
from ctlearn.tools.utils import model_conv_backend, validate_conv_backend  # noqa: E402


class LoggingModelCheckpoint(keras.callbacks.ModelCheckpoint):
    """Log checkpoint updates through the ctapipe tool logger.

    This keeps Keras checkpoint messages within the logging system used by
    ctapipe tools, while preserving ``ModelCheckpoint``'s save behavior.
    """

    def __init__(self, logger, *args, **kwargs):
        """Initialize the checkpoint callback with the owning tool's logger."""
        self.logger = logger
        super().__init__(*args, **kwargs)

    def on_epoch_end(self, epoch, logs=None):
        """Save the checkpoint and log whether the monitored metric improved."""
        logs = logs or {}

        if not self.save_best_only:
            self.logger.info("Epoch %d: saving model to %s", epoch + 1, self.filepath)
            super().on_epoch_end(epoch, logs)
            self.logger.info(
                "Epoch %d: finished saving model to %s", epoch + 1, self.filepath
            )
            return

        current = logs.get(self.monitor)
        if current is None:
            super().on_epoch_end(epoch, logs)
            return

        if self.monitor_op is None:
            self._set_monitor_op()

        if self._is_improvement(current, self.best):
            previous_best = self.best
            previous_loss = "None" if previous_best is None else f"{previous_best:.5f}"
            self.logger.info(
                "Epoch %d: %s improved from %s to %.5f, saving model to %s",
                epoch + 1,
                self.monitor,
                previous_loss,
                float(current),
                self.filepath,
            )
            super().on_epoch_end(epoch, logs)
            self.logger.info(
                "Epoch %d: finished saving model to %s", epoch + 1, self.filepath
            )
        else:
            self.logger.info(
                "Epoch %d: %s did not improve from %.5f",
                epoch + 1,
                self.monitor,
                float(self.best),
            )
            super().on_epoch_end(epoch, logs)


class RichProgressCallback(keras.callbacks.Callback):
    """Render Keras epoch/batch progress with Rich and log per-epoch metrics."""

    def __init__(
        self,
        *,
        n_epochs: int,
        steps_per_epoch: int | None = None,
        logger=None,
        initial_lr: float | None = None,
    ):
        super().__init__()
        self.n_epochs = n_epochs
        self.steps_per_epoch = steps_per_epoch
        self.logger = logger
        self.initial_lr = initial_lr
        self._progress: TrainingProgress | None = None
        self._epoch_start = 0.0
        self.train_start = 0.0
        self.epochs_completed = 0
        self.best_val_loss: float | None = None
        self.final_logs: dict[str, float] = {}
        self.final_lr: float | None = initial_lr

    def _current_lr(self, logs=None) -> float | None:
        if logs:
            for key in ("learning_rate", "lr"):
                if key in logs:
                    return float(logs[key])
        model = getattr(self, "model", None)
        opt = getattr(model, "optimizer", None)
        lr = getattr(opt, "learning_rate", None)
        if lr is None:
            return self.final_lr
        try:
            return float(keras.ops.convert_to_numpy(lr))
        except (TypeError, ValueError, RuntimeError):
            return self.final_lr

    def on_train_begin(self, logs=None):
        """Start the shared Rich training progress display."""
        self.train_start = time.perf_counter()
        self.epochs_completed = 0
        self.best_val_loss = None
        self.final_logs = {}
        self.final_lr = self.initial_lr
        self._progress = TrainingProgress(
            self.n_epochs,
            description="Training (Keras)",
        ).start()

    def on_epoch_begin(self, epoch, logs=None):
        """Start the batch progress task for ``epoch``."""
        self._epoch_start = time.perf_counter()
        if self._progress is not None:
            total_batches = self.params.get("steps") or self.steps_per_epoch
            self._progress.start_epoch(epoch, total_batches=total_batches)

    def on_train_batch_end(self, batch, logs=None):
        """Advance batch progress with the latest training loss and LR."""
        if self._progress is None:
            return
        loss = float(logs["loss"]) if logs and "loss" in logs else None
        self._progress.update_batch(advance=1, loss=loss, lr=self._current_lr(logs))

    def on_epoch_end(self, epoch, logs=None):
        """Finish the epoch bar and log structured metrics to the tool logger."""
        epoch_duration = time.perf_counter() - self._epoch_start
        logs = logs or {}
        loss = float(logs["loss"]) if "loss" in logs else None
        val_loss = float(logs["val_loss"]) if "val_loss" in logs else None
        lr = self._current_lr(logs)

        self.epochs_completed = epoch + 1
        self.final_logs = {k: float(v) for k, v in logs.items()}
        self.final_lr = lr
        if val_loss is not None and (
            self.best_val_loss is None or val_loss < self.best_val_loss
        ):
            self.best_val_loss = val_loss

        if self._progress is not None:
            self._progress.finish_epoch(loss=loss, val_loss=val_loss, lr=lr)

        if self.logger is not None:
            metrics_summary = " - ".join(
                f"{name}: {float(value):.4f}" for name, value in logs.items()
            )
            self.logger.info(
                "Epoch %d/%d - %s - time: %.2fs",
                epoch + 1,
                self.n_epochs,
                metrics_summary,
                epoch_duration,
            )

    def on_train_end(self, logs=None):
        """Stop the Rich progress display cleanly (idempotent)."""
        if self._progress is not None:
            self._progress.stop()
            self._progress = None


class TrainCTLearnKerasModel(TrainCTLearnModel):
    """
    Tool to train a ``~ctlearn.core.model.CTLearnModel`` Keras-based model on R1/DL1a data.

    The tool trains a CTLearn Keras-based model on the input data (R1 calibrated waveforms or DL1a images) and
    saves the trained model in the output directory. The input data is loaded from the input directories
    for signal and background events using the ``~dl1_data_handler.io.reader.base.DLDataReader`` and
    ``~ctlearn.io.keras.sequence.KerasSequence`` or ``~ctlearn.io.pytorch.dataset.PyTorchDataset``.
    The tool supports the following reconstruction tasks:
    - Classification of the primary particle type (gamma/proton)
    - Regression of the primary particle energy
    - Regression of the primary particle arrival direction based on the offsets in camera coordinates
    - Regression of the primary particle arrival direction based on the offsets in sky coordinates
    """

    name = "ctlearn-train-keras-model"
    description = __doc__
    classes = classes_with_traits(CTLearnModel) + classes_with_traits(DLDataReader)

    examples = """
    To train a Keras-based CTLearn model for the classification of the primary particle type:
    > ctlearn-train-keras-model \
        --signal /path/to/your/gammas_dl1_dir/ \
        --pattern-signal "gamma_*_run1.dl1.h5" \
        --pattern-signal "gamma_*_run10.dl1.h5" \
        --background /path/to/your/protons_dl1_dir/ \
        --pattern-background "proton_*_run1.dl1.h5" \
        --pattern-background "proton_*_run10.dl1.h5" \
        --output /path/to/your/type/ \
        --model-path /path/to/your/ctlearn_type_model.keras \
        --reco type \

    To train a Keras-based CTLearn model for the regression of the primary particle energy:
    > ctlearn-train-keras-model \
        --signal /path/to/your/gammas_dl1_dir/ \
        --pattern-signal "gamma_*_run1.dl1.h5" \
        --pattern-signal "gamma_*_run10.dl1.h5" \
        --output /path/to/your/energy/ \
        --model-path /path/to/your/ctlearn_energy_model.keras \
        --reco energy \

    To train a Keras-based CTLearn model for the regression of the primary particle
    arrival direction based on the offsets in camera coordinates:
    > ctlearn-train-keras-model \
        --signal /path/to/your/gammas_dl1_dir/ \
        --pattern-signal "gamma_*_run1.dl1.h5" \
        --pattern-signal "gamma_*_run10.dl1.h5" \
        --output /path/to/your/direction/ \
        --model-path /path/to/your/ctlearn_cameradirection_model.keras \
        --reco cameradirection \

    To train a Keras-based CTLearn model for the regression of the primary particle
    arrival direction based on the offsets in sky coordinates:
    > ctlearn-train-keras-model \
        --signal /path/to/your/gammas_dl1_dir/ \
        --pattern-signal "gamma_*_run1.dl1.h5" \
        --pattern-signal "gamma_*_run10.dl1.h5" \
        --output /path/to/your/direction/ \
        --model-path /path/to/your/ctlearn_skydirection_model.keras \
        --reco skydirection \
    """

    model_path = Path(
        default_value=None,
        allow_none=True,
        exists=False,
        directory_ok=False,
        file_ok=True,
        help="Model path to save the trained keras reconstructor model. Requires a .keras extension.",
    ).tag(config=True)

    aliases = {
        **TrainCTLearnModel.aliases,
        "model-path": "TrainCTLearnKerasModel.model_path",
    }

    def setup_framework(self):
        """
        Initialize the backend-specific parameters (e.g., PyTorch or Keras devices and distributed strategies).

        This method ensures that the hardware accelerators (like GPUs) are properly allocated
        and configures things like precision mixed-training and multi-processing workers.
        """
        # Set the model path if not provided
        if self.model_path is None:
            self.model_path = os.path.join(self.output_dir, "ctlearn_model.keras")
        # Ensure it has the correct .keras extension
        if self.model_path.suffix != ".keras":
            raise ToolConfigurationError(
                "The model path must have a .keras extension for Keras models."
            )
        # Create a MirroredStrategy.
        self.strategy = tf.distribute.MirroredStrategy()
        atexit.register(self.strategy._extended._collective_ops._lock.locked)  # type: ignore
        self.log.info("Number of devices: %s", self.strategy.num_replicas_in_sync)

        # Init the DLDataLoader for the
        self.training_loader = KerasSequence(
            DLDataReader=self.dl1dh_reader,
            indices=self.training_indices,
            tasks=self.reco_tasks,
            batch_size=self.batch_size * self.strategy.num_replicas_in_sync,
            random_seed=self.random_seed,
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )
        self.validation_loader = KerasSequence(
            DLDataReader=self.dl1dh_reader,
            indices=self.validation_indices,
            tasks=self.reco_tasks,
            batch_size=self.batch_size * self.strategy.num_replicas_in_sync,
            random_seed=self.random_seed,
            sort_by_intensity=self.sort_by_intensity,
            stack_telescope_images=self.stack_telescope_images,
        )

        # Set up the callbacks
        try:
            steps_per_epoch = len(self.training_loader)
        except TypeError:
            steps_per_epoch = None
        initial_lr = getattr(
            self,
            "learning_rate",
            self.optimizer.get("base_learning_rate")
            if isinstance(self.optimizer, dict)
            else None,
        )
        self._rich_progress_callback = RichProgressCallback(
            n_epochs=self.n_epochs,
            steps_per_epoch=steps_per_epoch,
            logger=self.log,
            initial_lr=initial_lr,
        )
        # Model checkpoint callback
        monitor = "val_loss"
        monitor_mode = "min"
        model_path = f"{self.output_dir}/ctlearn_model.keras"
        model_checkpoint_callback = LoggingModelCheckpoint(
            logger=self.log,
            filepath=model_path,
            monitor=monitor,
            verbose=0,
            mode=monitor_mode,
            save_best_only=self.save_best_validation_only,
        )
        # Tensorboard callback
        tensorboard_callback = keras.callbacks.TensorBoard(
            log_dir=self.output_dir, histogram_freq=1
        )
        # CSV logger callback
        csv_logger_callback = keras.callbacks.CSVLogger(
            filename=f"{self.output_dir}/training_log.csv", append=True
        )
        self.callbacks = [
            self._rich_progress_callback,
            model_checkpoint_callback,
            tensorboard_callback,
            csv_logger_callback,
        ]

        if self.early_stopping is not None:
            # EarlyStopping callback
            early_stopping_callback = keras.callbacks.EarlyStopping(
                monitor=self.early_stopping["monitor"],
                patience=self.early_stopping["patience"],
                verbose=self.early_stopping["verbose"],
                restore_best_weights=self.early_stopping["restore_best_weights"],
            )
            self.callbacks.append(early_stopping_callback)

        # Learning rate reducing callback
        if self.lr_reducing is not None:
            lr_reducing_callback = keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=self.lr_reducing["factor"],
                patience=self.lr_reducing["patience"],
                mode=monitor_mode,
                verbose=0,
                min_delta=self.lr_reducing["min_delta"],
                min_lr=self.lr_reducing["min_lr"],
            )
            self.callbacks.append(lr_reducing_callback)

    def start(self):
        """
        Execute the core logic of the tool.

        Depending on the tool, this method either orchestrates the training and validation
        loops across epochs, or it iterates through the input dataset to generate
        and save model predictions to the output file.
        """

        # Open a strategy scope.
        with self.strategy.scope():
            # Construct the model
            self.log.info("Setting up the Keras model.")
            self.model = CTLearnModel.from_name(
                f"Keras{self.model_type}",
                input_shape=self.training_loader.input_shape,
                tasks=self.reco_tasks,
                parent=self,
            ).model

            # Validate that the image mapper(s) and the model's conv backend
            # agree. This inspects the built model's layers rather than reading
            # the conv_backend trait, because LoadedModel wraps an already
            # trained model whose trait keeps its default value regardless of
            # what that model was actually built with.
            validate_conv_backend(
                self.dl1dh_reader.image_mappers, model_conv_backend(self.model)
            )

            # Select optimizer with appropriate arguments
            optimizers = {
                "Adadelta": lambda: keras.optimizers.Adadelta(
                    learning_rate=self.learning_rate
                ),
                "Adam": lambda: keras.optimizers.Adam(
                    learning_rate=self.learning_rate, epsilon=self.adam_epsilon
                ),
                "RMSProp": lambda: keras.optimizers.RMSprop(
                    learning_rate=self.learning_rate
                ),
                "SGD": lambda: keras.optimizers.SGD(learning_rate=self.learning_rate),
            }
            self.opt = optimizers[self.optimizer["name"]]()

            # Get the losses and metrics for the model
            losses, metrics = self._get_losses_and_mertics(self.reco_tasks)
            # Compile the model
            self.log.info("Compiling CTLearn model.")
            self.model.compile(optimizer=self.opt, loss=losses, metrics=metrics)

        # Train and evaluate the model
        self.log.info("Training and evaluating...")
        fit_start = time.perf_counter()
        try:
            self.model.fit(
                self.training_loader,
                validation_data=self.validation_loader,
                epochs=self.n_epochs,
                class_weight=self.dl1dh_reader.class_weight,
                callbacks=self.callbacks,
                verbose=0,
            )
        finally:
            self._rich_progress_callback.on_train_end()
        elapsed = time.perf_counter() - fit_start
        self.log.info("Training and evaluating finished successfully!")

        cb = self._rich_progress_callback
        summary_rows = [
            ("Backend", "Keras"),
            ("Model", self.model_type),
            ("Tasks", ", ".join(self.reco_tasks)),
            ("Epochs", f"{cb.epochs_completed}/{self.n_epochs}"),
        ]
        if "loss" in cb.final_logs:
            summary_rows.append(("Final loss", f"{cb.final_logs['loss']:.4f}"))
        if "val_loss" in cb.final_logs:
            summary_rows.append(("Final val_loss", f"{cb.final_logs['val_loss']:.4f}"))
        if cb.best_val_loss is not None:
            summary_rows.append(("Best val_loss", f"{cb.best_val_loss:.4f}"))
        if cb.final_lr is not None:
            summary_rows.append(("Final lr", f"{cb.final_lr:.2e}"))
        summary_rows.extend(
            [
                ("Duration", f"{elapsed:.2f}s"),
                ("Model path", str(self.model_path)),
            ]
        )
        print_summary_panel("Training Summary (Keras)", summary_rows)

    def _get_losses_and_mertics(self, tasks):
        """
        Build the fully connected head for the CTLearn model.

        Function to build the fully connected head of the CTLearn model using the specified parameters.

        Parameters
        ----------
        inputs : keras.layers.Layer
            Keras layer of the model.
        layers : dict
            Dictionary containing the number of neurons (as value) in the fully connected head for each task (as key).
        tasks : list
            List of tasks to build the head for.

        Returns
        -------
        logits : dict
            Dictionary containing the logits for each task.
        """
        losses, metrics = {}, {}
        if "type" in self.reco_tasks:
            losses["type"] = keras.losses.CategoricalCrossentropy(
                reduction="sum_over_batch_size"
            )
            metrics["type"] = [
                keras.metrics.CategoricalAccuracy(name="accuracy"),
                keras.metrics.AUC(name="auc"),
            ]
            # Temp fix till keras support class weights for multiple outputs or I wrote custom loss
            # https://github.com/keras-team/keras/issues/11735
            if len(tasks) == 1:
                losses = losses["type"]
                metrics = metrics["type"]
        if "energy" in self.reco_tasks:
            losses["energy"] = keras.losses.MeanAbsoluteError(
                reduction="sum_over_batch_size"
            )
            metrics["energy"] = keras.metrics.MeanAbsoluteError(name="mae_energy")
        if "cameradirection" in self.reco_tasks:
            losses["cameradirection"] = keras.losses.MeanAbsoluteError(
                reduction="sum_over_batch_size"
            )
            metrics["cameradirection"] = keras.metrics.MeanAbsoluteError(
                name="mae_cameradirection"
            )
        if "skydirection" in self.reco_tasks:
            losses["skydirection"] = keras.losses.MeanAbsoluteError(
                reduction="sum_over_batch_size"
            )
            metrics["skydirection"] = keras.metrics.MeanAbsoluteError(
                name="mae_skydirection"
            )
        return losses, metrics


def main():
    """
    Main entry point for the command-line tool.

    This function instantiates the Tool class and invokes its `run()` method,
    which sequentially executes the `setup()`, `start()`, and `finish()` methods.
    """
    run_cli(TrainCTLearnKerasModel)


if __name__ == "__main__":
    main()
