"""Symmetry-preserving camera image and label augmentations for CTLearn."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CameraAugmentation",
    "build_c6_rotation_luts",
    "rotate_camera_offsets",
]


@dataclass(frozen=True)
class _RotationLUT:
    """Precomputed bilinear gather lookup table for one discrete C6 step."""

    i0: np.ndarray
    j0: np.ndarray
    w00: np.ndarray
    w01: np.ndarray
    w10: np.ndarray
    w11: np.ndarray


def rotate_camera_offsets(cam_x, cam_y, k):
    """
    Rotate camera-frame offset coordinates by ``k * 60`` degrees.

    Matches ``ctapipe.instrument.CameraGeometry.rotate(k * 60 * deg)`` (clockwise in
    right-handed ``(x, y)`` camera coordinates):
    ``x' = cos(a)*x + sin(a)*y``, ``y' = -sin(a)*x + cos(a)*y``.

    Parameters
    ----------
    cam_x : float or numpy.ndarray
        Camera-frame x offset(s).
    cam_y : float or numpy.ndarray
        Camera-frame y offset(s).
    k : int
        Discrete 60-degree rotation step (``0..5``).

    Returns
    -------
    tuple
        Rotated ``(cam_x_rot, cam_y_rot)``.
    """
    k_mod = int(k) % 6
    if k_mod == 0:
        return cam_x, cam_y
    angle_rad = k_mod * (math.pi / 3.0)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return cos_a * cam_x + sin_a * cam_y, -sin_a * cam_x + cos_a * cam_y


def build_c6_rotation_luts(image_mapper):
    """
    Precompute aspect-aware bilinear LUTs for discrete 60-degree rotations.

    Supports any 2D hexagonal ``dl1_data_handler.ImageMapper`` (e.g., ``BilinearMapper``,
    ``BicubicMapper``, ``NearestNeighborMapper``, ``OversamplingMapper``) by querying its
    physical coordinate grid rather than assuming uniform square pixel spacing.

    Parameters
    ----------
    image_mapper : dl1_data_handler.ImageMapper
        Initialized 2D camera image mapper.

    Returns
    -------
    dict[int, _RotationLUT]
        Lookup tables keyed by ``k`` in ``1..5`` for rotations by ``k * 60`` degrees.
    """
    if (
        getattr(image_mapper, "cam_neighbor_array", None) is not None
        or getattr(image_mapper, "index_matrix", None) is not None
    ):
        raise ValueError(
            "C6 camera rotation requires a 2D mapped image grid, not IndexedConv."
        )

    pix_type = getattr(getattr(image_mapper, "geometry", None), "pix_type", None)
    pix_type_name = getattr(pix_type, "name", str(pix_type))
    if pix_type_name != "HEXAGON":
        raise ValueError(
            f"C6 camera rotation requires a hexagonal pixel geometry, got '{pix_type}'."
        )

    if getattr(image_mapper, "rebinning_mult_factor", 1) != 1:
        raise ValueError(
            "C6 camera rotation does not support rebinning_mult_factor != 1."
        )

    get_grids = (
        image_mapper._get_grids_for_interpolation
        if hasattr(image_mapper, "interpolation_image_shape")
        else image_mapper._get_grids_for_oversampling
    )
    _, output_grid = get_grids()

    internal_shape = int(image_mapper.internal_shape)
    if len(output_grid) != internal_shape * internal_shape:
        raise ValueError(
            f"Unexpected output grid length {len(output_grid)} for "
            f"internal_shape={internal_shape}."
        )

    pad = int(image_mapper.internal_pad)
    img_shape = int(image_mapper.image_shape)
    if img_shape < 2:
        raise ValueError(
            f"Image shape must be at least 2x2 for C6 LUT interpolation, got {img_shape}."
        )

    # ImageMapper._get_sparse_mapping_matrix() flips the row axis so row 0 is max +y
    og_2d = np.flip(
        output_grid.reshape(internal_shape, internal_shape, 2),
        axis=0,
    )[pad : pad + img_shape, pad : pad + img_shape]
    gx = og_2d[..., 0]
    gy = og_2d[..., 1]

    dx = float(gx[0, 1] - gx[0, 0])
    dy_down = float(gy[1, 0] - gy[0, 0])
    if dx == 0.0 or dy_down == 0.0:
        raise ValueError("Degenerate zero spacing in ImageMapper output grid.")
    x0 = float(gx[0, 0])
    y0 = float(gy[0, 0])

    luts = {}
    for k in range(1, 6):
        angle_rad = k * (math.pi / 3.0)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        # Inverse rotation (+k*60 CCW pull) produces clockwise +k*60 image rotation
        x_in = cos_a * gx - sin_a * gy
        y_in = sin_a * gx + cos_a * gy

        fi = (y_in - y0) / dy_down
        fj = (x_in - x0) / dx
        i0_raw = np.floor(fi).astype(np.intp)
        j0_raw = np.floor(fj).astype(np.intp)
        di = (fi - i0_raw).astype(np.float32)
        dj = (fj - j0_raw).astype(np.float32)

        valid = (
            (i0_raw >= 0)
            & (i0_raw + 1 < img_shape)
            & (j0_raw >= 0)
            & (j0_raw + 1 < img_shape)
        )
        i0 = np.clip(i0_raw, 0, img_shape - 2)
        j0 = np.clip(j0_raw, 0, img_shape - 2)

        mask = valid.astype(np.float32)
        w00 = ((1.0 - di) * (1.0 - dj) * mask)[None, :, :, None]
        w01 = ((1.0 - di) * dj * mask)[None, :, :, None]
        w10 = (di * (1.0 - dj) * mask)[None, :, :, None]
        w11 = (di * dj * mask)[None, :, :, None]
        luts[k] = _RotationLUT(
            i0=i0,
            j0=j0,
            w00=w00,
            w01=w01,
            w10=w10,
            w11=w11,
        )
    return luts


def _apply_lut(chunk, lut):
    """Apply a precomputed bilinear rotation LUT to an ``(M, H, W, C)`` batch slice."""
    return (
        lut.w00 * chunk[:, lut.i0, lut.j0, :]
        + lut.w01 * chunk[:, lut.i0, lut.j0 + 1, :]
        + lut.w10 * chunk[:, lut.i0 + 1, lut.j0, :]
        + lut.w11 * chunk[:, lut.i0 + 1, lut.j0 + 1, :]
    )


class CameraAugmentation:
    """
    Online training augmentation for monoscopic mapped camera images and labels.

    Applies up to three configurable transformations per batch element:
    1. Per-event charge gain jitter on integrated charge channels.
    2. Multiplicative time stretching and additive pixel-wise timing shift jitter on
       peak arrival time channels (only on non-zero active camera pixels).
    3. Discrete :math:`C_6` (``k * 60 deg``) hexagonal camera image rotation coupled
       with synchronized rotation of ``cam_coord_offset_x`` / ``cam_coord_offset_y``.
    """

    def __init__(
        self,
        image_mapper=None,
        c6_rotation=False,
        timing_jitter=False,
        timing_scale_range=(0.92, 1.08),
        timing_shift_std=0.25,
        gain_jitter=False,
        gain_scale_std=0.05,
        gain_scale_clip=(0.8, 1.2),
        channels=None,
        random_seed=None,
    ):
        self.c6_rotation = bool(c6_rotation)
        self.timing_jitter = bool(timing_jitter)
        self.gain_jitter = bool(gain_jitter)

        if len(timing_scale_range) != 2:
            raise ValueError(
                f"timing_scale_range must be a 2-tuple, got {timing_scale_range}."
            )
        t_min, t_max = float(timing_scale_range[0]), float(timing_scale_range[1])
        if t_min <= 0.0 or t_min > t_max:
            raise ValueError(
                f"Invalid timing_scale_range {timing_scale_range}: "
                "requires 0 < min <= max."
            )
        self.timing_scale_range = (t_min, t_max)

        self.timing_shift_std = float(timing_shift_std)
        if self.timing_shift_std < 0.0:
            raise ValueError(
                f"timing_shift_std must be non-negative, got {timing_shift_std}."
            )

        self.gain_scale_std = float(gain_scale_std)
        if self.gain_scale_std < 0.0:
            raise ValueError(
                f"gain_scale_std must be non-negative, got {gain_scale_std}."
            )

        if len(gain_scale_clip) != 2:
            raise ValueError(
                f"gain_scale_clip must be a 2-tuple, got {gain_scale_clip}."
            )
        g_min, g_max = float(gain_scale_clip[0]), float(gain_scale_clip[1])
        if g_min <= 0.0 or g_min > g_max:
            raise ValueError(
                f"Invalid gain_scale_clip {gain_scale_clip}: requires 0 < min <= max."
            )
        self.gain_scale_clip = (g_min, g_max)

        self.random_seed = None if random_seed is None else int(random_seed)
        self._creator_pid = os.getpid()
        self._creator_tid = threading.get_ident()
        self._rng_by_worker = {}

        (
            self._linear_charge_channels,
            self._log_charge_channels,
            self._timing_channels,
        ) = self._parse_channels(channels)

        if self.c6_rotation:
            if image_mapper is None:
                raise ValueError("image_mapper must be provided when c6_rotation=True.")
            self._luts = build_c6_rotation_luts(image_mapper)
        else:
            self._luts = None

    @staticmethod
    def _parse_channels(channels):
        if channels is None:
            return [0], [], None
        linear_charge = []
        log_charge = []
        timing = []
        for idx, ch_name in enumerate(channels):
            if "image" in ch_name:
                if "log" in ch_name:
                    log_charge.append(idx)
                else:
                    linear_charge.append(idx)
            elif "peak_time" in ch_name:
                timing.append(idx)
        return linear_charge, log_charge, timing

    @property
    def is_enabled(self):
        """Return whether at least one augmentation is active."""
        return self.c6_rotation or self.timing_jitter or self.gain_jitter

    def _get_rng(self):
        key = (os.getpid(), threading.get_ident())
        rng = self._rng_by_worker.get(key)
        if rng is None:
            if self.random_seed is None:
                seed_seq = np.random.SeedSequence()
            elif key == (self._creator_pid, self._creator_tid):
                seed_seq = np.random.SeedSequence(self.random_seed)
            else:
                seed_seq = np.random.SeedSequence([self.random_seed, key[0], key[1]])
            rng = np.random.default_rng(seed_seq)
            self._rng_by_worker[key] = rng
        return rng

    def _apply_gain_jitter(self, features, rng):
        batch_size = features.shape[0]
        g_min, g_max = self.gain_scale_clip
        if self.gain_scale_std > 0.0:
            gain_scales = np.clip(
                rng.normal(1.0, self.gain_scale_std, size=batch_size),
                g_min,
                g_max,
            ).astype(np.float32)
        else:
            gain_scales = np.ones(batch_size, dtype=np.float32)

        n_channels = features.shape[-1]
        for ch_idx in self._linear_charge_channels:
            if ch_idx < n_channels:
                features[:, :, :, ch_idx] *= gain_scales[:, None, None]
        if self._log_charge_channels:
            log_delta = np.log10(gain_scales).astype(np.float32)[:, None, None]
            for ch_idx in self._log_charge_channels:
                if ch_idx < n_channels:
                    ch_view = features[:, :, :, ch_idx]
                    active = ch_view != 0.0
                    features[:, :, :, ch_idx] = np.where(
                        active, ch_view + log_delta, ch_view
                    )

    def _apply_timing_jitter(self, features, rng):
        n_channels = features.shape[-1]
        if self._timing_channels is None:
            timing_channels = [1] if n_channels >= 2 else []
        else:
            timing_channels = [idx for idx in self._timing_channels if idx < n_channels]
        if not timing_channels:
            return

        batch_size = features.shape[0]
        t_min, t_max = self.timing_scale_range
        time_scales = rng.uniform(t_min, t_max, size=batch_size).astype(np.float32)

        charge_channels = [
            idx
            for idx in (self._linear_charge_channels + self._log_charge_channels)
            if idx < n_channels
        ]
        charge_active = None
        if charge_channels:
            charge_active = np.any(features[:, :, :, charge_channels] != 0.0, axis=-1)

        for ch_idx in timing_channels:
            ch_view = features[:, :, :, ch_idx]
            active = ch_view != 0.0
            if charge_active is not None:
                active = active | charge_active
            if self.timing_shift_std > 0.0:
                shifts = rng.normal(
                    0.0, self.timing_shift_std, size=ch_view.shape
                ).astype(np.float32)
                updated = ch_view * time_scales[:, None, None] + shifts
            else:
                updated = ch_view * time_scales[:, None, None]
            features[:, :, :, ch_idx] = np.where(active, updated, 0.0)

    def _apply_c6_rotation(self, features, cam_x, cam_y, rng):
        batch_size = features.shape[0]
        rot_ks = rng.integers(0, 6, size=batch_size)
        for k in range(1, 6):
            sel = rot_ks == k
            if not np.any(sel):
                continue
            features[sel] = _apply_lut(features[sel], self._luts[k])
            if cam_x is not None and cam_y is not None:
                rx, ry = rotate_camera_offsets(cam_x[sel], cam_y[sel], k)
                cam_x[sel] = rx
                cam_y[sel] = ry

    def apply(self, features, cam_coord_offset_x=None, cam_coord_offset_y=None):
        """
        Apply configured augmentations to a batch of monoscopic camera images.

        Parameters
        ----------
        features : numpy.ndarray
            Batch of 2D mapped images with shape ``(B, H, W, C)``.
        cam_coord_offset_x : numpy.ndarray, optional
            Ground-truth camera-frame x offset labels of shape ``(B,)``.
        cam_coord_offset_y : numpy.ndarray, optional
            Ground-truth camera-frame y offset labels of shape ``(B,)``.

        Returns
        -------
        tuple
            ``(augmented_features, cam_coord_offset_x, cam_coord_offset_y)``.
        """
        if not self.is_enabled:
            return features, cam_coord_offset_x, cam_coord_offset_y

        if features.ndim != 4:
            raise ValueError(
                f"Expected 4D (B, H, W, C) image batch, got shape {features.shape}."
            )

        out_features = np.array(features, dtype=np.float32, copy=True)
        out_cx = (
            None
            if cam_coord_offset_x is None
            else np.array(cam_coord_offset_x, copy=True)
        )
        out_cy = (
            None
            if cam_coord_offset_y is None
            else np.array(cam_coord_offset_y, copy=True)
        )

        rng = self._get_rng()
        if self.gain_jitter:
            self._apply_gain_jitter(out_features, rng)
        if self.timing_jitter:
            self._apply_timing_jitter(out_features, rng)
        if self.c6_rotation:
            self._apply_c6_rotation(out_features, out_cx, out_cy, rng)

        return out_features, out_cx, out_cy
