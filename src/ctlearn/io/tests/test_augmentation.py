import copy
import math
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.instrument.camera.geometry import PixelShape
from dl1_data_handler import BilinearMapper, OversamplingMapper
from dl1_data_handler.io.reader.image import DLImageReader
from torch.utils.data import DataLoader
from traitlets.config.loader import Config

from ctlearn.io.augmentation import (
    CameraAugmentation,
    _apply_lut,
    build_c6_rotation_luts,
    rotate_camera_offsets,
)
from ctlearn.io.keras.sequence import KerasSequence
from ctlearn.io.pytorch.dataset import PyTorchDataset
from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel
from ctlearn.tools.utils import get_lst1_subarray_description


@pytest.mark.parametrize(
    ("mapper_cls", "min_corr", "max_cog_err_m"),
    [
        (BilinearMapper, 0.999, 0.002),
        (OversamplingMapper, 0.99, 0.015),
    ],
)
def test_c6_rotation_lut_matches_rotated_geometry(
    mapper_cls,
    min_corr,
    max_cog_err_m,
):
    """LUT C6 rotations match re-mapping a physically rotated LST-1 geometry."""
    subarray = get_lst1_subarray_description()
    base_geom = copy.deepcopy(subarray.tel[1].camera.geometry)
    base_mapper = mapper_cls(copy.deepcopy(base_geom))
    luts = build_c6_rotation_luts(base_mapper)

    assert set(luts.keys()) == {1, 2, 3, 4, 5}

    h = int(base_mapper.image_shape)
    pad = int(base_mapper.internal_pad)
    get_grids = (
        base_mapper._get_grids_for_interpolation
        if hasattr(base_mapper, "interpolation_image_shape")
        else base_mapper._get_grids_for_oversampling
    )
    _, output_grid = get_grids()
    og_2d = np.flip(
        output_grid.reshape(
            base_mapper.internal_shape,
            base_mapper.internal_shape,
            2,
        ),
        axis=0,
    )[pad : pad + h, pad : pad + h]
    gx = og_2d[..., 0]
    gy = og_2d[..., 1]

    px = np.asarray(base_mapper.pix_x)[: base_mapper.n_pixels]
    py = np.asarray(base_mapper.pix_y)[: base_mapper.n_pixels]
    cam_x0, cam_y0 = 0.35, -0.25
    signal = np.exp(-((px - cam_x0) ** 2 + (py - cam_y0) ** 2) / 0.05).astype(
        np.float32
    )
    time_ch = (0.5 * px - 0.3 * py).astype(np.float32)

    img0 = np.asarray(base_mapper.mapping_table.T.dot(signal)).reshape(h, h)
    tim0 = np.asarray(base_mapper.mapping_table.T.dot(time_ch)).reshape(h, h)
    batch0 = np.stack([img0, tim0], axis=-1)[None, :, :, :].astype(np.float32)

    for k in range(1, 6):
        rot_geom = copy.deepcopy(base_geom)
        rot_geom.pix_rotation = rot_geom.pix_rotation + (k * 60.0) * u.deg
        rot_mapper = mapper_cls(rot_geom)
        expected_img = np.asarray(rot_mapper.mapping_table.T.dot(signal)).reshape(h, h)

        rotated = _apply_lut(batch0, luts[k])[0, :, :, 0]
        corr = float(np.corrcoef(expected_img.ravel(), rotated.ravel())[0, 1])
        assert corr >= min_corr

        rx_label, ry_label = rotate_camera_offsets(cam_x0, cam_y0, k)
        wsum = float(rotated.sum())
        cog_x = float((rotated * gx).sum() / wsum)
        cog_y = float((rotated * gy).sum() / wsum)
        assert math.hypot(cog_x - rx_label, cog_y - ry_label) <= max_cog_err_m

    rx0, ry0 = rotate_camera_offsets(cam_x0, cam_y0, 6)
    assert rx0 == cam_x0 and ry0 == cam_y0


@pytest.mark.parametrize(
    "channels", [["image", "peak_time"], ["log_image", "relative_peak_time"]]
)
def test_timing_and_gain_jitter_preserve_zero_borders(channels):
    """Gain and timing jitter modify active pixels without polluting zero borders."""
    features = np.zeros((4, 16, 16, 2), dtype=np.float32)
    features[:, 4:12, 4:12, 0] = 2.0 if "log" in channels[0] else 100.0
    features[:, 4:12, 4:12, 1] = 3.5
    baseline = features.copy()

    aug = CameraAugmentation(
        c6_rotation=False,
        timing_jitter=True,
        gain_jitter=True,
        gain_scale_std=0.05,
        gain_scale_clip=(0.8, 1.2),
        timing_scale_range=(0.92, 1.08),
        timing_shift_std=0.25,
        channels=channels,
        random_seed=7,
    )
    aug_features, cx, cy = aug.apply(features)

    assert cx is None and cy is None
    # Original buffer must not be mutated in place
    assert np.array_equal(features, baseline)
    # Zero borders outside camera / active patch stay strictly 0
    assert np.all(aug_features[:, :4, :, :] == 0.0)
    assert np.all(aug_features[:, 12:, :, :] == 0.0)
    assert np.all(aug_features[:, :, :4, :] == 0.0)
    assert np.all(aug_features[:, :, 12:, :] == 0.0)
    # Active center values are perturbed within bounds
    assert not np.allclose(aug_features[:, 4:12, 4:12, 0], baseline[:, 4:12, 4:12, 0])
    assert not np.allclose(aug_features[:, 4:12, 4:12, 1], baseline[:, 4:12, 4:12, 1])


def test_camera_augmentation_validation_guards():
    """Reject IndexedConv, non-hexagonal geometries, stereo mode, and skydirection."""
    indexed_mapper = SimpleNamespace(
        cam_neighbor_array=np.zeros((10, 6), dtype=np.int32),
        index_matrix=None,
        geometry=SimpleNamespace(pix_type=PixelShape.HEXAGON),
    )
    with pytest.raises(ValueError, match="IndexedConv"):
        CameraAugmentation(image_mapper=indexed_mapper, c6_rotation=True)

    square_mapper = SimpleNamespace(
        cam_neighbor_array=None,
        index_matrix=None,
        geometry=SimpleNamespace(pix_type=PixelShape.SQUARE),
    )
    with pytest.raises(ValueError, match="hexagonal"):
        CameraAugmentation(image_mapper=square_mapper, c6_rotation=True)

    with pytest.raises(ValueError, match="image_mapper must be provided"):
        CameraAugmentation(image_mapper=None, c6_rotation=True)

    with pytest.raises(ValueError, match="timing_scale_range"):
        CameraAugmentation(timing_jitter=True, timing_scale_range=(1.1, 0.9))


@pytest.mark.parametrize("dataloader_cls", [KerasSequence, PyTorchDataset])
def test_dataloader_c6_augmentation_integration_and_guards(
    dl1_gamma_file, dataloader_cls
):
    """Monoscopic datasets apply synchronized augmentation; stereo/skydirection are rejected."""
    mono_cfg = Config(
        {
            "DLImageReader": {
                "mode": "mono",
                "allowed_tels": [7],
                "focal_length_choice": "EQUIVALENT",
            }
        }
    )
    mono_reader = DLImageReader(input_url_signal=[dl1_gamma_file], config=mono_cfg)
    cam_mapper = mono_reader.image_mappers[mono_reader.cam_name]
    aug = CameraAugmentation(
        image_mapper=cam_mapper,
        c6_rotation=True,
        timing_jitter=True,
        gain_jitter=True,
        channels=mono_reader.channels,
        random_seed=42,
    )

    base_ds = dataloader_cls(
        DLDataReader=mono_reader,
        indices=[0, 1],
        tasks=["energy", "cameradirection"],
        **({"batch_size": 2} if dataloader_cls is KerasSequence else {}),
    )
    aug_ds = dataloader_cls(
        DLDataReader=mono_reader,
        indices=[0, 1],
        tasks=["energy", "cameradirection"],
        augmentation=aug,
        **({"batch_size": 2} if dataloader_cls is KerasSequence else {}),
    )

    if dataloader_cls is PyTorchDataset:
        feat_base, lbl_base = next(
            iter(DataLoader(base_ds, batch_size=2, shuffle=False))
        )
        feat_aug, lbl_aug = next(iter(DataLoader(aug_ds, batch_size=2, shuffle=False)))
        assert feat_aug.shape == feat_base.shape
        cam_base = lbl_base["cameradirection"].numpy()
        cam_aug = lbl_aug["cameradirection"].numpy()
    else:
        feat_base, lbl_base = base_ds[0]
        feat_aug, lbl_aug = aug_ds[0]
        assert feat_aug.shape == feat_base.shape
        cam_base = lbl_base["cameradirection"]
        cam_aug = lbl_aug["cameradirection"]

    # Rotation preserves radial offset magnitude |r| while changing components for k != 0
    r_base = np.hypot(cam_base[:, 0], cam_base[:, 1])
    r_aug = np.hypot(cam_aug[:, 0], cam_aug[:, 1])
    assert np.allclose(r_aug, r_base, atol=1e-5)

    # Skydirection targets with C6 rotation must raise
    with pytest.raises(ValueError, match="skydirection"):
        dataloader_cls(
            DLDataReader=mono_reader,
            indices=[0],
            tasks=["skydirection"],
            augmentation=aug,
        )

    # Stereo mode with augmentation must raise
    stereo_cfg = Config(
        {
            "DLImageReader": {
                "mode": "stereo",
                "allowed_tels": [7, 13],
                "focal_length_choice": "EQUIVALENT",
            }
        }
    )
    stereo_reader = DLImageReader(input_url_signal=[dl1_gamma_file], config=stereo_cfg)
    with pytest.raises(ValueError, match="mono"):
        dataloader_cls(
            DLDataReader=stereo_reader,
            indices=[0],
            tasks=["energy"],
            stack_telescope_images=True,
            augmentation=aug,
        )


def test_train_tool_augmentation_only_on_training_loader(dl1_gamma_file, tmp_path):
    """TrainCTLearnPyTorchModel attaches augmentation only to training_dataset."""
    cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy", "cameradirection"],
                "batch_size": 1,
                "output_dir": str(tmp_path / "train_out"),
                "augmentation": {
                    "c6_rotation": True,
                    "timing_jitter": True,
                    "gain_jitter": True,
                },
            },
            "DLImageReader": {
                "mode": "mono",
                "allowed_tels": [7],
                "focal_length_choice": "EQUIVALENT",
            },
        }
    )
    tool = TrainCTLearnPyTorchModel(config=cfg)
    tool.setup()
    assert tool.training_dataset.augmentation is not None
    assert tool.validation_dataset.augmentation is None

    bad_cfg = Config(
        {
            "TrainCTLearnPyTorchModel": {
                "input_dir_signal": str(dl1_gamma_file.parent),
                "file_pattern_signal": dl1_gamma_file.name,
                "reco_tasks": ["energy", "cameradirection"],
                "batch_size": 1,
                "output_dir": str(tmp_path / "bad_out"),
                "augmentation": {"unknown_option": True},
            },
            "DLImageReader": {
                "mode": "mono",
                "allowed_tels": [7],
                "focal_length_choice": "EQUIVALENT",
            },
        }
    )
    bad_tool = TrainCTLearnPyTorchModel(config=bad_cfg)
    with pytest.raises(ToolConfigurationError, match="Unknown augmentation"):
        bad_tool.setup()
