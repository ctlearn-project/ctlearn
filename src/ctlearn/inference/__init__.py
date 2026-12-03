"""Fast ONNX and TensorRT inference utilities for CTLearn."""

from importlib import import_module

__all__ = [
    "ImageMapperModule",
    "MappedCTLearnWrapper",
    "MultiTaskCTLearnWrapper",
    "ONNXInferenceEngine",
    "TensorRTInferenceEngine",
    "build_trt_engine_from_onnx",
    "compute_trt_cache_key",
    "convert_onnx_to_fp16",
    "export_keras_to_onnx",
    "export_multi_task_to_onnx",
    "export_pytorch_to_onnx",
    "get_trt_cache_path",
    "load_inference_engine",
    "read_engine_metadata",
    "read_onnx_metadata",
]

_LAZY_MODULES = {
    **dict.fromkeys(
        (
            "ImageMapperModule",
            "MappedCTLearnWrapper",
            "MultiTaskCTLearnWrapper",
        ),
        ".mapper_layer",
    ),
    **dict.fromkeys(
        (
            "convert_onnx_to_fp16",
            "export_pytorch_to_onnx",
            "export_multi_task_to_onnx",
            "export_keras_to_onnx",
            "read_onnx_metadata",
        ),
        ".export",
    ),
    **dict.fromkeys(
        (
            "ONNXInferenceEngine",
            "TensorRTInferenceEngine",
            "build_trt_engine_from_onnx",
            "load_inference_engine",
            "read_engine_metadata",
            "compute_trt_cache_key",
            "get_trt_cache_path",
        ),
        ".engines",
    ),
}


def __getattr__(name):
    """Dynamically import and return requested inference symbols."""
    try:
        module_name = _LAZY_MODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = import_module(module_name, __name__)
    return getattr(module, name)
