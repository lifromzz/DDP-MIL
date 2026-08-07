"""Data loading compatible with prototype_token_mil splits and features."""

import gc
import re
from pathlib import Path
from random import shuffle
from typing import Dict, Iterator, List, Sequence, Tuple

import pandas as pd
import torch
from torch import Tensor
from tqdm import tqdm

from model import FrequencyTransform


SUBTYPE_SUFFIX = re.compile(r"_(KIRC|KIRP|KICH)$")


def candidate_slide_names(slide_name: str) -> List[str]:
    names = [slide_name]
    match = SUBTYPE_SUFFIX.search(slide_name)
    if match:
        names.append(slide_name[: match.start()])
    expanded = []
    for name in names:
        expanded.append(name)
        if "-11Z-" in name:
            expanded.append(name.replace("-11Z-", "-01Z-", 1))
    return list(dict.fromkeys(expanded))


def resolve_feature_path(feature_dir: Path, slide_name: str) -> Path:
    for candidate in candidate_slide_names(slide_name):
        path = feature_dir / f"{candidate}.pt"
        if path.exists():
            return path
    raise FileNotFoundError(f"No feature file for {slide_name} under {feature_dir}")


def read_split(split_path: Path, sheet_name: str) -> pd.DataFrame:
    if split_path.is_dir():
        csv_path = split_path / f"{sheet_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        return pd.read_csv(csv_path)
    if split_path.suffix.lower() == ".csv":
        return pd.read_csv(split_path)
    return pd.read_excel(split_path, sheet_name=sheet_name)


def slide_name_column(frame: pd.DataFrame) -> str:
    for name in ("file_name", "filename"):
        if name in frame.columns:
            return name
    raise KeyError("Split must contain a file_name or filename column")


class FeatureStore:
    """Load requested splits onto a target device and keep them cached."""

    def __init__(
        self,
        feature_dir: Path,
        split_path: Path,
        all_sheet_names: Sequence[str],
        stage: str = "l3",
        device: torch.device = None,
        input_dim: int = None,
        frequency_representation: str = "band_magnitude",
        num_frequency_bands: int = 256,
    ) -> None:
        self.feature_dir = feature_dir
        self.split_path = split_path
        self.stage = stage
        self.all_sheet_names = tuple(all_sheet_names)
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device if device is not None else default_device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested but CUDA is unavailable.")
        self.frequency_transform = FrequencyTransform(
            input_dim=input_dim if input_dim is not None else self._infer_input_dim(),
            representation=frequency_representation,
            num_bands=num_frequency_bands,
            cache_features=False,
        ).to(self.device)
        self.cached_splits: Dict[
            str, Tuple[List[Tensor], List[Tensor], List[int]]
        ] = {}

    def _infer_input_dim(self) -> int:
        for sheet_name in self.all_sheet_names:
            frame = read_split(self.split_path, sheet_name)
            name_col = slide_name_column(frame)
            for name in frame[name_col].astype(str):
                try:
                    path = resolve_feature_path(self.feature_dir, name)
                except FileNotFoundError:
                    continue
                value = torch.load(path, map_location="cpu")
                if isinstance(value, dict):
                    value = value[self.stage]
                return int(value.shape[-1])
        raise RuntimeError(
            "Cannot infer feature dimension from {}".format(self.feature_dir)
        )

    def release(self, keep: Sequence[str] = ()) -> None:
        keep = set(keep)
        for sheet_name in list(self.cached_splits):
            if sheet_name in keep:
                continue
            bags, frequency_bags, _ = self.cached_splits.pop(sheet_name)
            del bags, frequency_bags
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def release_all(self) -> None:
        self.release(keep=())

    def _load_sheet_features(
        self, sheet_name: str, slide_names: Sequence[str]
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        unique_names = sorted(set(slide_names))
        features: Dict[str, Tensor] = {}
        frequency_features: Dict[str, Tensor] = {}
        load_bar = tqdm(
            unique_names,
            total=len(unique_names),
            desc="Loading {} to {}".format(sheet_name, self.device),
            unit="slide",
        )
        for name in load_bar:
            load_bar.set_postfix_str(name[:32])
            try:
                path = resolve_feature_path(self.feature_dir, name)
            except FileNotFoundError:
                continue
            value = torch.load(path, map_location=self.device)
            if isinstance(value, dict):
                value = value[self.stage]
            feature = torch.nan_to_num(
                value.to(device=self.device, dtype=torch.float32)
            )
            features[name] = feature
            with torch.no_grad():
                frequency_features[name] = self.frequency_transform(feature)
        return features, frequency_features

    def get_split(
        self,
        sheet_name: str,
        min_patches: int = 20,
        release_others: bool = False,
    ) -> Tuple[List[Tensor], List[Tensor], List[int]]:
        if sheet_name not in self.all_sheet_names:
            raise KeyError(
                "Unknown sheet {!r}; expected one of {}".format(
                    sheet_name,
                    self.all_sheet_names,
                )
            )
        if release_others:
            self.release(keep=(sheet_name,))
        if sheet_name in self.cached_splits:
            return self.cached_splits[sheet_name]

        frame = read_split(self.split_path, sheet_name)
        name_col = slide_name_column(frame)
        names = frame[name_col].astype(str).tolist()
        features, frequency_features = self._load_sheet_features(
            sheet_name, names
        )
        bags, frequency_bags, labels = [], [], []
        for name, label in zip(names, frame["label"]):
            bag = features.get(name)
            if bag is None or len(bag) < min_patches:
                continue
            bags.append(bag)
            frequency_bags.append(frequency_features[name])
            labels.append(int(label))
        if not bags:
            raise RuntimeError(f"No valid slides found for split {sheet_name}")
        self.cached_splits[sheet_name] = (bags, frequency_bags, labels)
        return bags, frequency_bags, labels


def iterate_bags(
    bags: Sequence[Tensor],
    frequency_bags: Sequence[Tensor],
    labels: Sequence[int],
    batch_size: int,
    device: torch.device,
    sample_instances: int = 0,
    random_order: bool = True,
) -> Iterator[Dict[str, Tensor]]:
    indices = list(range(len(bags)))
    if random_order:
        shuffle(indices)
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        if len(selected) == 1:
            index = selected[0]
            bag = bags[index]
            frequency_bag = frequency_bags[index]
            if 0 < sample_instances < len(bag):
                chosen = torch.randperm(
                    len(bag), device=bag.device
                )[:sample_instances]
                bag = bag[chosen]
                frequency_bag = frequency_bag[chosen]
            yield {
                "x": bag,
                "frequency_x": frequency_bag,
                # The single-bag model fast path does not inspect this vector.
                "batch": torch.zeros(1, dtype=torch.long, device=device),
                "y": torch.tensor(
                    [labels[index]], dtype=torch.long, device=device
                ),
            }
            continue
        batch_features, batch_frequency_features, batch_ids = [], [], []
        for bag_id, index in enumerate(selected):
            bag = bags[index]
            frequency_bag = frequency_bags[index]
            if 0 < sample_instances < len(bag):
                chosen = torch.randperm(len(bag), device=bag.device)[:sample_instances]
                bag = bag[chosen]
                frequency_bag = frequency_bag[chosen]
            batch_features.append(bag)
            batch_frequency_features.append(frequency_bag)
            batch_ids.append(
                torch.full((len(bag),), bag_id, dtype=torch.long, device=bag.device)
            )
        yield {
            "x": torch.cat(batch_features).to(device, non_blocking=True),
            "frequency_x": torch.cat(batch_frequency_features).to(
                device, non_blocking=True
            ),
            "batch": torch.cat(batch_ids).to(device, non_blocking=True),
            "y": torch.tensor(
                [labels[index] for index in selected],
                dtype=torch.long,
                device=device,
            ),
        }
