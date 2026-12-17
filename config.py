"""Dataset definitions and portable path resolution for DDP-MIL."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


FEATURE_DIMS = {
    "ssl_DINO_p16_vit_level1_256": 384,
    "prov_level1_256": 1536,
    "ssl_BT_r50_level1_256": 2048,
    "ssl_BT_r50_level1_224": 2048,
    "prov_gigapath_level1_256": 1536,
}

DATASET_FEATURES = {
    "TCGA_RCC": ("ssl_BT_r50_level1_256", "prov_level1_256"),
    "CPTAC": ("ssl_BT_r50_level1_224", "prov_level1_256"),
    "Camelyon16": ("ssl_BT_r50_level1_256", "prov_level1_256"),
    "TCGA_NSCLC": ("ssl_BT_r50_level1_256", "prov_level1_256"),
    "TCGA_BRCA": ("ssl_DINO_p16_vit_level1_256", "prov_level1_256"),
    "TCGA_ESCA": ("ssl_DINO_p16_vit_level1_256", "prov_level1_256"),
}

NUM_CLASSES = {
    "TCGA_RCC": 3,
    "CPTAC": 3,
    "Camelyon16": 2,
    "TCGA_NSCLC": 2,
    "TCGA_BRCA": 2,
    "TCGA_ESCA": 2,
}

NUM_SPLITS = {
    "TCGA_RCC": 4,
    "CPTAC": 4,
    "Camelyon16": 5,
    "TCGA_NSCLC": 5,
    "TCGA_BRCA": 5,
    "TCGA_ESCA": 5,
}

KFOLD_DATASETS = {"TCGA_RCC", "CPTAC", "Camelyon16", "TCGA_NSCLC"}


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved settings for one dataset and one feature extractor."""

    name: str
    feature_name: str
    feature_dir: Path
    split_path: Path
    input_dim: int
    num_classes: int
    num_splits: int

    def sheet_names(self, split_id: int) -> Tuple[str, str, str]:
        split_kind = "fold" if self.name in KFOLD_DATASETS else "seed"
        suffix = f"{split_kind}{split_id}"
        return f"train_{suffix}", f"val_{suffix}", f"test_{suffix}"


def _default_split_path(dataset: str, split_root: Path) -> Path:
    if dataset == "TCGA_RCC":
        return split_root / dataset / "Kfold_4_seed0.xlsx"
    if dataset == "CPTAC":
        return split_root / dataset / "Kfold_4_seed0_new.xlsx"
    return split_root / dataset


def get_dataset_config(
    name: str,
    feature_name: str,
    *,
    feature_dir: Optional[Path] = None,
    split_path: Optional[Path] = None,
    data_root: Path = Path("data"),
    split_root: Path = Path("splits"),
    input_dim: Optional[int] = None,
    num_classes: Optional[int] = None,
    num_splits: Optional[int] = None,
) -> DatasetConfig:
    """Resolve a built-in dataset configuration with optional CLI overrides."""

    if name not in DATASET_FEATURES:
        raise KeyError(f"Unknown dataset: {name}")
    if feature_name not in DATASET_FEATURES[name] and input_dim is None:
        raise ValueError(
            f"Unknown feature {feature_name!r} for {name}. "
            "Pass --input-dim to use a custom feature extractor."
        )
    resolved_dim = input_dim if input_dim is not None else FEATURE_DIMS[feature_name]
    return DatasetConfig(
        name=name,
        feature_name=feature_name,
        feature_dir=Path(feature_dir)
        if feature_dir is not None
        else Path(data_root) / name / feature_name,
        split_path=Path(split_path)
        if split_path is not None
        else _default_split_path(name, Path(split_root)),
        input_dim=resolved_dim,
        num_classes=num_classes if num_classes is not None else NUM_CLASSES[name],
        num_splits=num_splits if num_splits is not None else NUM_SPLITS[name],
    )
