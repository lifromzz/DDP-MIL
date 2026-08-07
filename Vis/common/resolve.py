"""Resolve a slide short name / filename to SVS, patch dir, and feature path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .paths import (
    DATASET_ROOT,
    FEATURE_NAME,
    FEATURE_STAGE,
    PATCH_DIR_NAME,
    SUBTYPES,
)


@dataclass(frozen=True)
class SlidePaths:
    query: str
    slide_name: str
    subtype: str
    wsi_path: Path
    patch_dir: Path
    feature_path: Path
    label: Optional[int] = None
    category_name: Optional[str] = None


def get_slide_name(name_or_path: str) -> str:
    """TCGA-XX-XXXX-01Z-00-DX1 from full SVS name or path."""
    basename = Path(name_or_path).name
    if basename.lower().endswith(".svs"):
        basename = basename[: -len(".svs")]
    return basename.split(".")[0]


def _match_svs(directory: Path, slide_name: str) -> Optional[Path]:
    exact = directory / f"{slide_name}.svs"
    if exact.exists():
        return exact
    matches = sorted(directory.glob(f"{slide_name}*.svs"))
    if matches:
        return matches[0]
    return None


def _load_label_lookup(dataset_root: Path) -> dict:
    labels_csv = dataset_root / "labels.csv"
    lookup = {}
    if not labels_csv.exists():
        return lookup
    import csv

    with labels_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row.get("filename") or row.get("file_name") or ""
            slide = get_slide_name(filename)
            try:
                label = int(row.get("label", -1))
            except ValueError:
                label = None
            lookup[slide] = {
                "label": label,
                "category_name": row.get("category_name"),
            }
    return lookup


def resolve_slide(
    query: str,
    dataset_root: Path = DATASET_ROOT,
    feature_name: str = FEATURE_NAME,
    preferred_subtype: Optional[str] = None,
) -> SlidePaths:
    """
    Find SVS / patches / features for a user-provided name.

    Accepts:
      - short slide id: TCGA-A3-3306-01Z-00-DX1
      - full SVS filename / path
    """
    slide_name = get_slide_name(query)
    label_lookup = _load_label_lookup(dataset_root)
    meta = label_lookup.get(slide_name, {})

    subtypes = []
    if preferred_subtype:
        subtypes.append(preferred_subtype)
    if meta.get("category_name") in SUBTYPES:
        subtypes.append(meta["category_name"])
    subtypes.extend(SUBTYPES)
    # preserve order, unique
    seen = set()
    ordered = []
    for s in subtypes:
        if s not in seen:
            ordered.append(s)
            seen.add(s)

    for subtype in ordered:
        root = dataset_root / subtype
        if not root.is_dir():
            continue
        wsi = _match_svs(root, slide_name)
        if wsi is None:
            continue
        patch_dir = root / "Patches" / PATCH_DIR_NAME / slide_name
        feature_path = (
            root / "represention" / feature_name / FEATURE_STAGE / f"{slide_name}.pt"
        )
        if not patch_dir.is_dir():
            raise FileNotFoundError(
                f"Found WSI {wsi} but missing patch dir: {patch_dir}"
            )
        if not feature_path.exists():
            # still return path; caller may extract features on the fly
            pass
        return SlidePaths(
            query=query,
            slide_name=slide_name,
            subtype=subtype,
            wsi_path=wsi,
            patch_dir=patch_dir,
            feature_path=feature_path,
            label=meta.get("label"),
            category_name=meta.get("category_name", subtype),
        )

    raise FileNotFoundError(
        f"Cannot find SVS for '{slide_name}' under {dataset_root} "
        f"in subtypes {list(SUBTYPES)}"
    )
