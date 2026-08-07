"""Shared utilities for DualBranchPrototypeMIL visualization."""

from .resolve import resolve_slide
from .features import load_coords_and_features
from .model_utils import load_dual_branch_model, run_inference
from .heatmap import (
    generate_jet_heatmap,
    generate_multi_color_map,
    save_top_patches,
    normalize_scores,
)
from .longpath import path_exists, to_long_path

__all__ = [
    "resolve_slide",
    "load_coords_and_features",
    "load_dual_branch_model",
    "run_inference",
    "generate_jet_heatmap",
    "generate_multi_color_map",
    "save_top_patches",
    "normalize_scores",
    "path_exists",
    "to_long_path",
]
