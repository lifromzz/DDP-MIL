"""Load patch coordinates and instance features."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .paths import LEVEL0_PATCH_SIZE, SSL_ENCODER_WEIGHT
from .resolve import SlidePaths


class PatchDataset(Dataset):
    def __init__(self, patch_paths, transform=None):
        self.patch_paths = patch_paths
        self.transform = transform

    def __len__(self):
        return len(self.patch_paths)

    def __getitem__(self, idx):
        img = Image.open(self.patch_paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


def list_patches(patch_dir: Path):
    patch_files = [f for f in patch_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    patch_files.sort(key=lambda p: int(p.stem.split("_")[0]))
    coords = []
    paths = []
    for path in patch_files:
        parts = path.stem.split("_")
        if len(parts) < 3:
            raise ValueError(f"Unexpected patch name (need index_x_y): {path.name}")
        x, y = int(parts[1]), int(parts[2])
        coords.append((x, y))
        paths.append(path)
    return np.asarray(coords, dtype=np.int64), paths


def extract_features_with_resnet(
    patch_paths,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Same BT ResNet50 trunk used by DistMIL Vis / training SSL features."""
    import sys
    from pathlib import Path as P

    encoder_dir = P(__file__).resolve().parents[1] / "patch_encoder"
    if str(encoder_dir) not in sys.path:
        sys.path.insert(0, str(encoder_dir.parent))

    from Vis.patch_encoder.ResNet50_based import resnet50

    if not SSL_ENCODER_WEIGHT.exists():
        raise FileNotFoundError(
            f"SSL encoder weight not found: {SSL_ENCODER_WEIGHT}"
        )

    model = resnet50(pretrained=True, key="BT", progress=False).to(device)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )
    loader = DataLoader(
        PatchDataset(patch_paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    feats = []
    with torch.no_grad():
        for batch in loader:
            feats.append(model(batch.to(device)).cpu())
    return torch.cat(feats, dim=0)


def load_precomputed_features(feature_path: Path) -> torch.Tensor:
    value = torch.load(feature_path, map_location="cpu")
    if isinstance(value, dict):
        # prefer common stage keys
        for key in ("stage4", "l3", "features", "feat"):
            if key in value:
                value = value[key]
                break
        else:
            # single-entry dict
            if len(value) == 1:
                value = next(iter(value.values()))
            else:
                raise KeyError(
                    f"Feature dict keys {list(value.keys())}; expected stage4/l3"
                )
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.float()


def load_coords_and_features(
    slide: SlidePaths,
    device: torch.device,
    extract: bool = False,
    batch_size: int = 64,
) -> Tuple[np.ndarray, torch.Tensor, list]:
    """
    Returns:
      coords (N, 2) level0 absolute pixels
      features (N, D)
      patch_paths list[Path]
    """
    coords, patch_paths = list_patches(slide.patch_dir)
    print(f"[INFO] Patches: {len(patch_paths)} @ {slide.patch_dir}")

    if extract or not slide.feature_path.exists():
        if not extract and not slide.feature_path.exists():
            print(
                f"[WARN] Precomputed feature missing: {slide.feature_path}; "
                "extracting with BT ResNet50"
            )
        print(f"[INFO] Extracting features on device={device} ...")
        features = extract_features_with_resnet(
            patch_paths, device=device, batch_size=batch_size
        )
    else:
        features = load_precomputed_features(slide.feature_path)
        print(f"[INFO] Loaded features: {slide.feature_path} shape={tuple(features.shape)}")

    if features.shape[0] != len(patch_paths):
        raise RuntimeError(
            f"Feature/patch count mismatch: {features.shape[0]} vs {len(patch_paths)}"
        )
    return coords, features, patch_paths


def infer_level0_patch_size(coords: np.ndarray, default: int = LEVEL0_PATCH_SIZE) -> int:
    """Estimate level0 patch stride from neighboring coordinates."""
    if coords.shape[0] < 2:
        return default
    # prefer unique sorted deltas on each axis
    for axis in (0, 1):
        vals = np.unique(coords[:, axis])
        if len(vals) >= 2:
            diffs = np.diff(np.sort(vals))
            diffs = diffs[diffs > 0]
            if len(diffs):
                return int(np.median(diffs))
    return default
