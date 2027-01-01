"""Physics-based synthetic lighting augmentations in linear RGB space.

Simulates real-world lighting shifts on 54-sticker cube scans:
  1. Exact sRGB -> linear RGB inverse gamma transform before optical operations.
  2. Planckian blackbody color-temperature shifts (~2200K warm to ~9000K cool).
  3. Exposure/gain scaling + sensor shot/read noise.
  4. Per-face webcam AWB/exposure drift (simulating unlocked camera AWB).
  5. Partial-patch specular glare & residual glare washout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] to linear RGB in [0, 1]."""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB in [0, 1] to sRGB in [0, 1]."""
    x = np.clip(linear, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def kelvin_to_rgb_gains(kelvin: float) -> np.ndarray:
    """Approximate Planckian illuminant RGB gains normalized to neutral ~6500K."""
    t = np.clip(kelvin, 1800.0, 12000.0) / 100.0

    # Tanner Helland blackbody approximation
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * np.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * np.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0

    srgb = np.clip(np.array([r, g, b], dtype=np.float32) / 255.0, 0.05, 1.0)
    lin = srgb_to_linear(srgb)
    # Normalize so mean channel gain is 1.0
    return (lin / np.mean(lin)).astype(np.float32)


@dataclass(frozen=True)
class LightingAugmentConfig:
    """Ranges for physics-based synthetic lighting augmentation."""

    kelvin_range: tuple[float, float] = (2200.0, 9000.0)
    exposure_range: tuple[float, float] = (0.28, 1.75)
    per_face_gain_jitter: float = 0.14      # Simulates webcam AWB/AE drift between faces
    per_face_wb_jitter: float = 0.08
    per_sticker_shading_jitter: float = 0.08
    shot_noise_std: float = 0.018
    read_noise_std: float = 0.012
    glare_prob: float = 0.12                # Probability a sticker gets residual glare washout
    glare_strength_range: tuple[float, float] = (0.10, 0.45)
    shade_variation_jitter: float = 0.06    # Simulates Cube A vs Cube B sticker shade shifts


def augment_cube_rgb(
    rgb_54x3: np.ndarray,
    rng: np.random.Generator,
    config: LightingAugmentConfig = LightingAugmentConfig(),
) -> np.ndarray:
    """Apply a physically plausible lighting transform to a (54, 3) RGB [0..255] cube scan."""
    lin = srgb_to_linear(rgb_54x3.astype(np.float32) / 255.0)  # (54, 3)

    # 1. Global Planckian color temperature shift + exposure scaling
    kelvin = float(rng.uniform(*config.kelvin_range))
    wb_gains = kelvin_to_rgb_gains(kelvin)  # (3,)
    exposure = float(rng.uniform(*config.exposure_range))
    lin = lin * (wb_gains[None, :] * exposure)

    # 2. Per-face AWB & exposure drift (6 faces x 9 stickers)
    lin_faces = lin.reshape(6, 9, 3)
    face_exp = rng.uniform(
        1.0 - config.per_face_gain_jitter, 1.0 + config.per_face_gain_jitter, size=(6, 1, 1)
    ).astype(np.float32)
    face_wb = rng.uniform(
        1.0 - config.per_face_wb_jitter, 1.0 + config.per_face_wb_jitter, size=(6, 1, 3)
    ).astype(np.float32)
    lin_faces = lin_faces * face_exp * face_wb

    # 3. Slight per-sticker angle shading + cross-cube shade variation
    sticker_shade = rng.uniform(
        1.0 - config.per_sticker_shading_jitter,
        1.0 + config.per_sticker_shading_jitter,
        size=(6, 9, 1),
    ).astype(np.float32)
    lin = (lin_faces * sticker_shade).reshape(54, 3)

    # 4. Partial specular glare washout on a random subset of stickers
    glare_mask = rng.random(54) < config.glare_prob
    if np.any(glare_mask):
        strengths = rng.uniform(*config.glare_strength_range, size=(54, 1)).astype(np.float32)
        glare_color = wb_gains[None, :]  # Specular reflection takes illuminant color
        lin = np.where(glare_mask[:, None], lin * (1.0 - strengths) + glare_color * strengths, lin)

    # 5. Sensor shot + read noise in linear space
    shot = rng.normal(0.0, config.shot_noise_std, size=lin.shape).astype(np.float32) * np.sqrt(
        np.clip(lin, 0.0, 1.0)
    )
    read = rng.normal(0.0, config.read_noise_std, size=lin.shape).astype(np.float32)
    lin = np.clip(lin + shot + read, 0.0, 1.0)

    # 6. Back to sRGB [0..255]
    return (linear_to_srgb(lin) * 255.0).astype(np.float32)


def make_lighting_preset_config(preset: str) -> LightingAugmentConfig:
    """Return a targeted synthetic lighting preset for stress-testing (warm/dim/glare)."""
    if preset == "warm":
        return LightingAugmentConfig(
            kelvin_range=(2300.0, 2900.0),
            exposure_range=(0.75, 1.20),
            glare_prob=0.05,
        )
    if preset == "dim":
        return LightingAugmentConfig(
            kelvin_range=(3500.0, 6500.0),
            exposure_range=(0.25, 0.45),
            shot_noise_std=0.035,
            read_noise_std=0.025,
            glare_prob=0.03,
        )
    if preset == "glare":
        return LightingAugmentConfig(
            kelvin_range=(4500.0, 7000.0),
            exposure_range=(0.95, 1.45),
            glare_prob=0.35,
            glare_strength_range=(0.20, 0.55),
        )
    raise ValueError(f"Unknown lighting preset: {preset!r}")
