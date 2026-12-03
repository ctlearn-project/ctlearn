"""ctlearn command line tools."""

__all__ = [
    "ExportCTLearnModel",
    "LST1PredictionTool",
    "LoggingModelCheckpoint",
    "MonoPredictCTLearnModel",
    "StereoPredictCTLearnModel",
    "TrainCTLearnKerasModel",
    "TrainCTLearnModel",
    "TrainCTLearnPyTorchModel",
]


def __getattr__(name):
    """
    Dynamically retrieve and return the requested attribute from the module.
    """
    if name == "TrainCTLearnModel":
        from .train_model import TrainCTLearnModel

        return TrainCTLearnModel
    if name == "TrainCTLearnKerasModel":
        from .keras.train_model import TrainCTLearnKerasModel

        return TrainCTLearnKerasModel
    if name == "LoggingModelCheckpoint":
        from .keras.train_model import LoggingModelCheckpoint

        return LoggingModelCheckpoint
    if name == "TrainCTLearnPyTorchModel":
        from .pytorch.train_model import TrainCTLearnPyTorchModel

        return TrainCTLearnPyTorchModel
    if name == "LST1PredictionTool":
        from .predict_LST1 import LST1PredictionTool

        return LST1PredictionTool
    if name == "MonoPredictCTLearnModel":
        from .predict_mono_model import MonoPredictCTLearnModel

        return MonoPredictCTLearnModel
    if name == "StereoPredictCTLearnModel":
        from .predict_stereo_model import StereoPredictCTLearnModel

        return StereoPredictCTLearnModel
    if name == "ExportCTLearnModel":
        from .export_model import ExportCTLearnModel

        return ExportCTLearnModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
