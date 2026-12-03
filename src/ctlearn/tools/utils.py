"""
Utility functions for the CTLearn tools.
"""

import os
import pathlib
import sys
from enum import Enum
from importlib.resources import as_file, files

import keras_hexagdly as hgly
from ctapipe.core import Provenance
from ctapipe.core.traits import TraitError
from ctapipe.instrument import SubarrayDescription
from ctapipe.instrument.optics import FocalLengthKind

__all__ = [
    "FrameworkType",
    "get_lst1_subarray_description",
    "model_conv_backend",
    "setup_framework",
    "validate_conv_backend",
    "validate_saved_reader_config",
    "validate_trait_dict",
]


def validate_trait_dict(trait_dict, required_keys):
    """
    Validate that a dictionary contains all required keys.

    Parameters
    ----------
    trait_dict : dict
        Dictionary to validate.
    required_keys : set
        Set of required keys.

    Returns
    -------
    bool
        True if the dictionary contains all required keys.  Otherwise, raises a TraitError.
    """
    missing_keys = required_keys - trait_dict.keys()
    if missing_keys:
        raise TraitError(f"Dict is missing required key(s): {', '.join(missing_keys)}")
    return True


def _normalize_config_value(value):
    """Normalize config values across JSON-deserialized and native traitlet types."""
    if isinstance(value, (set, frozenset)):
        return sorted((_normalize_config_value(v) for v in value), key=repr)
    if isinstance(value, tuple):
        return [_normalize_config_value(v) for v in value]
    if isinstance(value, list):
        return [_normalize_config_value(v) for v in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Enum):
        return _normalize_config_value(value.value)
    return value


def validate_saved_reader_config(saved_config, current_config):
    """Validate that prediction ``DLDataReader`` settings match saved checkpoint config."""
    if (
        isinstance(saved_config, dict)
        and isinstance(current_config, dict)
        and "DLDataReader" in saved_config
        and "DLDataReader" in current_config
    ):
        for key, saved_val in saved_config["DLDataReader"].items():
            current_val = current_config["DLDataReader"].get(key)
            if current_val is not None and (
                _normalize_config_value(current_val)
                != _normalize_config_value(saved_val)
            ):
                raise ValueError(
                    f"Configuration mismatch: The model was trained with DLDataReader.{key}={saved_val}, "
                    f"but you are trying to predict with {key}={current_val}. "
                    "Adjust the prediction configuration to match."
                )


def get_lst1_subarray_description(focal_length_choice=FocalLengthKind.EFFECTIVE):
    """
    Load subarray description from bundled file

    Parameters
    ----------
    focal_length_choice : FocalLengthKind
        Choice of focal length to use.  Options are ``FocalLengthKind.EQUIVALENT``
        and ``FocalLengthKind.EFFECTIVE``. Default is ``FocalLengthKind.EFFECTIVE``.

    Returns
    -------
    SubarrayDescription
        Subarray description of the LST-1 telescope.
    """
    with as_file(files("ctlearn") / "resources/LST-1_SubarrayDescription.h5") as path:
        Provenance().add_input_file(path, role="SubarrayDescription")
        return SubarrayDescription.from_hdf(
            path, focal_length_choice=focal_length_choice
        )


class FrameworkType(Enum):
    """
    Deep learning framework type enumeration.

    This enumeration specifies which deep learning framework to use for
    model training and inference. CTLearn supports both Keras (TensorFlow backend)
    and PyTorch frameworks.

    Attributes:
        KERAS (int): Use Keras/TensorFlow framework (value: 1)
            - Advantages: High-level API, easy to use, good for prototyping
            - TensorFlow 2.x with Keras API
            - Suitable for production deployment

        PYTORCH (int): Use PyTorch framework (value: 2)
            - Advantages: Dynamic computation graphs, flexible, research-friendly
            - PyTorch 1.x or 2.x
            - Better for custom architectures and experimental models

    Example:
        >>> from ctlearn.core.ctlearn_enum import FrameworkType
        >>> framework = FrameworkType.PYTORCH
        >>> print(framework.name)  # 'PYTORCH'
        >>> print(framework.value)  # 'PyTorch'
    """

    KERAS = "Keras"
    PYTORCH = "PyTorch"
    ONNX = "ONNX"
    TENSORRT = "TensorRT"


def setup_framework(model_paths):
    """
    Detects the deep learning framework from model paths, ensures consistency,
    and configures the hardware devices for distributed or single-device execution.

    This function iterates through the provided model paths, infers the framework
    (Keras or PyTorch) based on file extensions, and ensures all models belong
    to the same framework. It then initializes the appropriate hardware setup
    (e.g., MirroredStrategy for Keras, CUDA/CPU device for PyTorch).

    Parameters
    ----------
    model_paths : list of str or pathlib.Path or None
        A list of paths pointing to the saved model files. `None` values are ignored.

    Returns
    -------
    tuple
        A tuple containing:
        - framework_type (FrameworkType): The identified framework enum (FrameworkType.KERAS or FrameworkType.PYTORCH).
        - num_devices (int): The number of devices available/configured for the framework.
        - strategy (tf.distribute.Strategy or None): The TensorFlow distribution strategy if Keras is detected, else None.
        - device (torch.device or None): The PyTorch target device if PyTorch is detected, else None.

    Raises
    ------
    IOError
        If no valid model paths are provided, or if multiple inconsistent frameworks
        are detected across the provided paths.
    """

    def _detect_framework(path_val):
        """
        Determines framework based on file extension.
        Returns FrameworkType or raises TraitError.
        """
        path = pathlib.Path(path_val)
        ext = path.suffix.lower()
        if ext in [".keras", ".h5"]:
            return FrameworkType["KERAS"]
        elif ext in [".pt", ".pth"]:
            return FrameworkType["PYTORCH"]
        elif ext == ".onnx":
            return FrameworkType["ONNX"]
        elif ext in [".engine", ".trt"]:
            return FrameworkType["TENSORRT"]
        else:
            raise TraitError(
                f"Invalid model extension '{ext}' for file '{path}'. "
                "Expected '.keras' or '.h5' for Keras, '.pt' or '.pth' for PyTorch, "
                "'.onnx' for ONNX, or '.engine' or '.trt' for TensorRT."
            )

    # Detect frameworks from all non-None paths
    detected_frameworks = {}
    for path in model_paths:
        if path is not None:
            detected_frameworks[path] = _detect_framework(path)
    # Fail immediately if no valid model paths are provided
    if not detected_frameworks:
        raise OSError(
            "No model paths were specified. At least one valid model path "
            "(.keras/.h5 for Keras, .pt/.pth for PyTorch, .onnx for ONNX, "
            "or .engine/.trt for TensorRT) must be provided."
        )
    # Verify consistency across specified paths
    unique_frameworks = set(detected_frameworks.values())
    if len(unique_frameworks) > 1:
        details = ", ".join(f"{p}: {fw.value}" for p, fw in detected_frameworks.items())
        raise OSError(
            f"Inconsistent model frameworks detected across paths: {details}. "
            "All specified model files must belong to the same framework."
        )
    # Set framework directly from the detected FrameworkType enum
    framework_type = next(iter(unique_frameworks))
    # Configure framework-specific hardware/device setup
    strategy, device = None, None
    num_devices = 1
    if framework_type == FrameworkType.KERAS:
        os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass

        strategy = tf.distribute.MirroredStrategy()
        num_devices = strategy.num_replicas_in_sync
    elif framework_type == FrameworkType.PYTORCH:
        import torch

        if torch.cuda.is_available():
            device = torch.device("cuda")
            num_devices = torch.cuda.device_count()
        else:
            device = torch.device("cpu")
            num_devices = 1
    return framework_type, num_devices, strategy, device


def validate_conv_backend(image_mappers, conv_backend):
    """
    Validate that the image mapper(s) used to build the input and the
    model's convolution backend agree with each other.

    ``HexagdlyMapper`` output is hex-addressed and must be paired with a
    model built with ``conv_backend="hexagdly"``; a square-mapped input
    (e.g. from ``BilinearMapper``) must be paired with
    ``conv_backend="square"``. Nothing else currently enforces this pairing,
    so a mismatch would otherwise silently train/predict on geometrically
    meaningless input.

    Since ``image_mapper_type`` is a ``TelescopeParameter``, each telescope
    type can be given a different mapper. A model has a single
    ``conv_backend``, so mixing hex-addressed and square-mapped telescope
    types in one run cannot be valid either way and is rejected explicitly.

    Parameters
    ----------
    image_mappers : dict
        Dictionary of ``dl1_data_handler.image_mapper.ImageMapper`` instances,
        keyed by camera name, as built by ``DLDataReader.image_mappers``.
    conv_backend : str
        The model's ``conv_backend`` trait value (``"square"`` or
        ``"hexagdly"``).

    Returns
    -------
    bool
        True if the mapper(s) and conv backend agree. Otherwise, raises a
        ValueError.
    """
    hex_cameras = sorted(
        camera
        for camera, mapper in image_mappers.items()
        if type(mapper).__name__ == "HexagdlyMapper"
    )
    square_cameras = sorted(set(image_mappers) - set(hex_cameras))
    if hex_cameras and square_cameras:
        raise ValueError(
            "Mixed hex-addressed and square-mapped image mappers are not "
            f"supported by a single model: HexagdlyMapper is used for "
            f"{hex_cameras}, but {square_cameras} use a square mapper. A model "
            "has one conv_backend, so every telescope type must use the same "
            "kind of mapper."
        )
    mapper_is_hex = bool(hex_cameras)
    model_is_hex = conv_backend == "hexagdly"
    if mapper_is_hex != model_is_hex:
        raise ValueError(
            "Mismatch between image_mapper_type and the model's conv_backend: "
            f"HexagdlyMapper in use = {mapper_is_hex}, conv_backend = {conv_backend!r}. "
            "HexagdlyMapper output must be paired with a model built with "
            "conv_backend='hexagdly', and a square-mapped input (e.g. from "
            "BilinearMapper) must be paired with conv_backend='square'."
        )
    return True


def model_conv_backend(model):
    """
    Determine the convolution backend a (possibly loaded-from-disk) Keras
    or PyTorch model actually uses, by inspecting its layers directly.

    Used at prediction time, where models are loaded via
    ``keras.saving.load_model`` or ``torch.load`` rather than built through
    ``CTLearnModel.from_name``, so no ``conv_backend`` trait is available to
    read -- the loaded layers are the only ground truth for what the model
    was actually built with.

    Parameters
    ----------
    model : keras.Model or torch.nn.Module
        A (possibly nested) Keras model or PyTorch module to inspect.

    Returns
    -------
    str
        ``"hexagdly"`` if any layer in the model (recursing into nested
        sub-models) is a ``keras_hexagdly`` or ``pytorch_hexagdly`` layer,
        otherwise ``"square"``.
    """

    if hasattr(model, "conv_backend"):
        return model.conv_backend

    def _uses_hexagdly(layer):
        """
        Determine if Hexagdly is used within the neural network model architecture.
        """
        if isinstance(layer, (hgly.Conv2d, hgly.MaxPool2d)):
            return True
        sublayers = getattr(layer, "layers", None)
        return sublayers is not None and any(_uses_hexagdly(sub) for sub in sublayers)

    # A PyTorch model can only exist once torch is imported, so this check
    # never imports torch (or pytorch_hexagdly) for a Keras model.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(model, torch.nn.Module):
        import pytorch_hexagdly as phgly

        if any(isinstance(m, (phgly.Conv2d, phgly.MaxPool2d)) for m in model.modules()):
            return "hexagdly"

    return "hexagdly" if _uses_hexagdly(model) else "square"
