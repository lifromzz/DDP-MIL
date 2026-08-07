"""Portable defaults for WSI visualization.

Every path can be overridden with a command-line option. Environment variables
are provided for the optional on-the-fly patch encoder.
"""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIS_ROOT = PROJECT_ROOT / "Vis"

DATASET_ROOT = Path(os.environ.get("DBPMIL_WSI_ROOT", PROJECT_ROOT / "data" / "TCGA_RCC"))
SUBTYPES = ("KICH", "KIRC", "KIRP")
CLASS_NAMES = ("KICH", "KIRC", "KIRP")

FEATURE_NAME = "ssl_BT_r50_level1_256"
PATCH_DIR_NAME = "patches_level1_256"
FEATURE_STAGE = "stage4"
LEVEL0_PATCH_SIZE = 1024

DEFAULT_RUN_DIR = (
    PROJECT_ROOT / "runs" / "TCGA_RCC" / FEATURE_NAME / "split_0"
)
DEFAULT_CHECKPOINT = DEFAULT_RUN_DIR / "best.pth"
DEFAULT_CONFIG = DEFAULT_RUN_DIR / "config.json"

SSL_ENCODER_WEIGHT = Path(
    os.environ.get("DBPMIL_ENCODER_WEIGHT", PROJECT_ROOT / "weights" / "bt_rn50_ep200.torch")
)
