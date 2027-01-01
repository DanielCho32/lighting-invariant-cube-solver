"""(Milestone 2) Linear-RGB augmentations, center-conditioned MLP, ΔE baseline, and calibration."""

from cube_solver.model.augmentations import (
    LightingAugmentConfig,
    augment_cube_rgb,
    linear_to_srgb,
    make_lighting_preset_config,
    srgb_to_linear,
)
from cube_solver.model.baselines import RawHSVBaseline, SixCenterDeltaEBaseline
from cube_solver.model.calibration import (
    CalibrationReport,
    apply_temperature,
    compute_ece,
    compute_nll,
    fit_temperature,
)
from cube_solver.model.classifier import FeatureMode, StickerColorMLP, extract_feature_matrix
from cube_solver.model.features import (
    build_center_conditioned_features,
    build_white_balance_features,
    white_balance_rgb,
)

__all__ = [
    "CalibrationReport",
    "FeatureMode",
    "LightingAugmentConfig",
    "RawHSVBaseline",
    "SixCenterDeltaEBaseline",
    "StickerColorMLP",
    "apply_temperature",
    "augment_cube_rgb",
    "build_center_conditioned_features",
    "build_white_balance_features",
    "compute_ece",
    "compute_nll",
    "extract_feature_matrix",
    "fit_temperature",
    "linear_to_srgb",
    "make_lighting_preset_config",
    "srgb_to_linear",
    "white_balance_rgb",
]
