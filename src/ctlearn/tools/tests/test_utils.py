import os
import subprocess
import sys

import pytest
from ctapipe.core.traits import TraitError

from ctlearn.tools.utils import (
    setup_framework,
    validate_trait_dict,
)


def test_validate_trait_dict_rejects_missing_keys():
    with pytest.raises(TraitError, match="missing required key"):
        validate_trait_dict({"hello": "world"}, {"required"})


@pytest.mark.parametrize(
    ("model_paths", "error", "message"),
    [
        ([], OSError, "No model paths"),
        (["model.invalid"], TraitError, "Invalid model extension"),
        (
            ["model.keras", "model.pt"],
            OSError,
            "Inconsistent model frameworks",
        ),
    ],
)
def test_setup_framework_rejects_invalid_model_paths(model_paths, error, message):
    with pytest.raises(error, match=message):
        setup_framework(model_paths)


def test_import_tools_utils_does_not_import_tensorflow_or_keras_hexagdly():
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    code = (
        "import sys; "
        "import ctlearn.tools.utils; "
        "assert 'keras_hexagdly' not in sys.modules; "
        "assert 'tensorflow' not in sys.modules; "
        "assert 'keras' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_model_conv_backend_pytorch_does_not_import_keras_hexagdly():
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    code = (
        "import sys; "
        "import torch.nn as nn; "
        "from ctlearn.tools.utils import model_conv_backend; "
        "assert model_conv_backend(nn.Conv2d(2, 4, kernel_size=3)) == 'square'; "
        "assert 'keras_hexagdly' not in sys.modules; "
        "assert 'tensorflow' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
