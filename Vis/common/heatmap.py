"""WSI heatmap rendering utilities (adapted from DistMIL Vis)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from PIL import Image


def normalize_scores(scores: np.ndarray, independent_axis: Optional[int] = None) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if independent_axis is None:
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min < 1e-8:
            return np.full_like(scores, 0.5)
        return (scores - s_min) / (s_max - s_min)
    s_min = scores.min(axis=independent_axis, keepdims=True)
    s_max = scores.max(axis=independent_axis, keepdims=True)
    return (scores - s_min) / (s_max - s_min + 1e-8)


def _read_wsi_thumbnail_openslide(wsi_path: Path, level: int = 2):
    from openslide import OpenSlide

    slide = OpenSlide(str(wsi_path))
    level = min(level, slide.level_count - 1)
    ds = float(slide.level_downsamples[level])
    read_w, read_h = slide.level_dimensions[level]
    region = slide.read_region((0, 0), level, (read_w, read_h))
    raw = np.array(region.convert("RGB"))
    slide.close()
    return raw, ds, read_w, read_h, level


_THUMB_CACHE = {}


def _read_wsi_thumbnail_from_patches(
    coords: np.ndarray,
    patch_paths: Sequence[Path],
    patch_size: int = 1024,
    max_side: int = 4096,
):
    """
    Rebuild a downsampled WSI canvas by pasting patch JPEGs (no OpenSlide).
    Coordinates are level0 pixels; patch images are typically 256x256.
    """
    cache_key = (
        str(Path(patch_paths[0]).parent) if patch_paths else "",
        int(patch_size),
        int(max_side),
        int(coords.shape[0]),
    )
    if cache_key in _THUMB_CACHE:
        return _THUMB_CACHE[cache_key]

    coords = np.asarray(coords)
    max_x = int(coords[:, 0].max() + patch_size)
    max_y = int(coords[:, 1].max() + patch_size)
    ds = max(1.0, max(max_x, max_y) / float(max_side))
    read_w = max(1, int(np.ceil(max_x / ds)))
    read_h = max(1, int(np.ceil(max_y / ds)))
    canvas = np.full((read_h, read_w, 3), 255, dtype=np.uint8)
    patch_w = max(1, int(round(patch_size / ds)))
    patch_h = max(1, int(round(patch_size / ds)))

    for i, path in enumerate(patch_paths):
        px = int(coords[i, 0] / ds)
        py = int(coords[i, 1] / ds)
        px_end = min(px + patch_w, read_w)
        py_end = min(py + patch_h, read_h)
        if px_end <= px or py_end <= py:
            continue
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((px_end - px, py_end - py), Image.BILINEAR)
            canvas[py:py_end, px:px_end] = np.array(img)
        except Exception:
            continue
    print(
        f"[INFO] Built thumbnail from patches: {read_w}x{read_h}, "
        f"downsample={ds:.1f}x (OpenSlide not used)"
    )
    result = (canvas, ds, read_w, read_h, -1)
    _THUMB_CACHE[cache_key] = result
    return result


_THUMB_CACHE = {}
_OPENSLIDE_AVAILABLE = None


def _has_openslide() -> bool:
    global _OPENSLIDE_AVAILABLE
    if _OPENSLIDE_AVAILABLE is None:
        try:
            import openslide  # noqa: F401

            _OPENSLIDE_AVAILABLE = True
        except Exception:
            _OPENSLIDE_AVAILABLE = False
    return bool(_OPENSLIDE_AVAILABLE)


def _read_wsi_thumbnail(
    wsi_path: Path,
    level: int = 2,
    coords: Optional[np.ndarray] = None,
    patch_paths: Optional[Sequence[Path]] = None,
    patch_size: int = 1024,
):
    if _has_openslide():
        try:
            return _read_wsi_thumbnail_openslide(wsi_path, level=level)
        except Exception as exc:
            print(f"[WARN] OpenSlide read failed ({exc}); trying patch mosaic")
    elif coords is not None and patch_paths is not None:
        # only warn once
        if not getattr(_read_wsi_thumbnail, "_warned", False):
            print("[WARN] OpenSlide not installed; using patch mosaic fallback")
            _read_wsi_thumbnail._warned = True  # type: ignore[attr-defined]
    if coords is None or patch_paths is None:
        raise RuntimeError(
            "OpenSlide is unavailable and no patch fallback was provided. "
            "Install openslide-python (+ OpenSlide binaries) or pass patch_paths."
        )
    return _read_wsi_thumbnail_from_patches(
        coords, patch_paths, patch_size=patch_size
    )


def _save_jet_colorbar(colorbar_path: Path) -> None:
    """Save a standalone jet colorbar with no tick numbers or labels."""
    colorbar_path = Path(colorbar_path)
    colorbar_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(0.6, 3.2))
    sm = cm.ScalarMappable(cmap="jet", norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=ax)
    cbar.set_ticks([])
    cbar.ax.tick_params(labelleft=False, labelright=False, length=0)
    ext = colorbar_path.suffix.lower()
    if ext == ".pdf":
        fig.savefig(colorbar_path, format="pdf", dpi=150, bbox_inches="tight")
    else:
        fig.savefig(colorbar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Colorbar saved: {colorbar_path}")


def generate_jet_heatmap(
    scores: np.ndarray,
    coords: np.ndarray,
    wsi_path: Path,
    output_path: Path,
    patch_size: int = 1024,
    level: int = 2,
    alpha: float = 0.5,
    title: str = "Attention Heatmap",
    save_original: bool = True,
    blue_base: bool = True,
    patch_paths: Optional[Sequence[Path]] = None,
    already_normalized: bool = False,
    colorbar_path: Optional[Path] = None,
):
    """Overlay a single-channel score map with jet colormap on the WSI.

    By default applies min-max normalization to bring scores into [0, 1].
    Pass already_normalized=True if scores are already min-max scaled.

    The heatmap image itself has no title/text/colorbar. The colorbar is
    written to a separate file (default: ``<output_dir>/jet_colorbar.png``).
    ``title`` is kept for API compatibility and is unused.
    """
    _ = title  # heatmap has no text overlay
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not already_normalized:
        scores = normalize_scores(scores)
    raw, ds, read_w, read_h, level = _read_wsi_thumbnail(
        wsi_path,
        level=level,
        coords=coords,
        patch_paths=patch_paths,
        patch_size=patch_size,
    )
    thumbnail = raw.astype(np.float32)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if save_original:
        original_path = output_path.with_name(
            output_path.stem.replace("_attention", "") + "_original.png"
        )
        if original_path == output_path:
            original_path = output_path.with_name(output_path.stem + "_original.png")
        Image.fromarray(raw).save(original_path, format="PNG")
        print(f"[INFO] WSI original saved: {original_path}")

    blue = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    if blue_base:
        thumbnail[:] = (1 - alpha) * thumbnail + alpha * blue

    patch_w = max(1, int(round(patch_size / ds)))
    patch_h = max(1, int(round(patch_size / ds)))
    cmap = cm.get_cmap("jet")

    for i, score in enumerate(scores):
        px = int(coords[i, 0] / ds)
        py = int(coords[i, 1] / ds)
        px_end = min(px + patch_w, read_w)
        py_end = min(py + patch_h, read_h)
        if px >= read_w or py >= read_h or px_end <= px or py_end <= py:
            continue
        color = np.array(cmap(score)[:3]) * 255.0
        if blue_base:
            thumbnail[py:py_end, px:px_end] = thumbnail[py:py_end, px:px_end] + alpha * (
                color - blue
            )
        else:
            thumbnail[py:py_end, px:px_end] = (
                (1 - alpha) * thumbnail[py:py_end, px:px_end] + alpha * color
            )

    result = np.clip(thumbnail, 0, 255).astype(np.uint8)

    # Heatmap only: no title, axes, or colorbar.
    ext = output_path.suffix.lower()
    if ext == ".pdf":
        fig, ax = plt.subplots(figsize=(result.shape[1] / 100, result.shape[0] / 100), dpi=100)
        ax.imshow(result)
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.savefig(output_path, format="pdf", dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
    else:
        Image.fromarray(result).save(output_path)

    if colorbar_path is None:
        # One shared colorbar file per output directory (jet is always 0-1).
        colorbar_path = output_path.parent / "jet_colorbar.png"
    colorbar_path = Path(colorbar_path)
    _save_jet_colorbar(colorbar_path)

    print(f"[INFO] Heatmap saved: {output_path} ({read_w}x{read_h}, level={level})")
    return result


def generate_multi_color_map(
    scores: np.ndarray,
    coords: np.ndarray,
    wsi_path: Path,
    output_path: Path,
    labels: Optional[Sequence[str]] = None,
    patch_size: int = 1024,
    level: int = 2,
    alpha: float = 0.45,
    title: str = "Prototype Attention Map",
    patch_paths: Optional[Sequence[Path]] = None,
):
    """
    Color-mix multiple channels on one WSI (like DistMIL routing map).
    scores: (N, K), independently min-max normalized per channel before calling,
            or raw (will be normalized here per channel).
    """
    scores = normalize_scores(np.asarray(scores, dtype=np.float64), independent_axis=0)
    n, k = scores.shape
    raw, ds, read_w, read_h, level = _read_wsi_thumbnail(
        wsi_path,
        level=level,
        coords=coords,
        patch_paths=patch_paths,
        patch_size=patch_size,
    )
    thumbnail = raw.astype(np.float32)

    if k <= 10:
        cmap = plt.get_cmap("tab10")
        colors = [np.array(cmap(i)[:3]) * 255.0 for i in range(k)]
    else:
        cmap = plt.get_cmap("hsv")
        colors = [np.array(cmap(i / max(k, 1))[:3]) * 255.0 for i in range(k)]

    patch_w = max(1, int(round(patch_size / ds)))
    patch_h = max(1, int(round(patch_size / ds)))
    for i in range(n):
        px = int(coords[i, 0] / ds)
        py = int(coords[i, 1] / ds)
        px_end = min(px + patch_w, read_w)
        py_end = min(py + patch_h, read_h)
        if px >= read_w or py >= read_h or px_end <= px or py_end <= py:
            continue
        combined = np.zeros(3, dtype=np.float64)
        for c in range(k):
            combined += scores[i, c] * colors[c]
        intensity = float(scores[i].max())
        if intensity > 0:
            thumbnail[py:py_end, px:px_end] = (1 - alpha) * thumbnail[
                py:py_end, px:px_end
            ] + alpha * combined

    _ = title  # heatmap has no text overlay
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = np.clip(thumbnail, 0, 255).astype(np.uint8)

    # Heatmap only: no title, axes, or legend.
    ext = output_path.suffix.lower()
    if ext == ".pdf":
        fig, ax = plt.subplots(
            figsize=(result.shape[1] / 100, result.shape[0] / 100), dpi=100
        )
        ax.imshow(result)
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.savefig(output_path, format="pdf", dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
    else:
        Image.fromarray(result).save(output_path)

    # Legend saved as a separate file.
    if labels is None:
        labels = [f"Proto {i}" for i in range(k)]
    legend_path = output_path.with_name(
        f"{output_path.stem}_legend{output_path.suffix or '.png'}"
    )
    fig_leg, ax_leg = plt.subplots(figsize=(3.2, max(1.5, 0.35 * k)))
    ax_leg.axis("off")
    legend = [
        mpatches.Patch(color=colors[i] / 255.0, label=labels[i]) for i in range(k)
    ]
    ax_leg.legend(handles=legend, loc="center", fontsize=9, frameon=False)
    if legend_path.suffix.lower() == ".pdf":
        fig_leg.savefig(legend_path, format="pdf", dpi=150, bbox_inches="tight")
    else:
        fig_leg.savefig(legend_path, dpi=150, bbox_inches="tight")
    plt.close(fig_leg)
    print(f"[INFO] Multi-color map saved: {output_path}")
    print(f"[INFO] Legend saved: {legend_path}")


def save_top_patches(
    scores: np.ndarray,
    coords: np.ndarray,
    patch_paths: Sequence[Path],
    output_dir: Path,
    top_n: int = 20,
    prefix: str = "top",
    copy_files: bool = True,
    wsi_path: Optional[Path] = None,
    patch_size: int = 1024,
):
    """Save / copy highest-scoring patches."""
    scores = np.asarray(scores).reshape(-1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(scores)[::-1][:top_n]

    if copy_files and patch_paths is not None:
        for rank, idx in enumerate(order):
            src = Path(patch_paths[idx])
            dst = output_dir / f"{rank + 1:02d}_score_{scores[idx]:.4f}_{src.name}"
            shutil.copy2(src, dst)
        print(f"[INFO] Copied {len(order)} patches -> {output_dir}")
        return

    if wsi_path is None:
        raise ValueError("Need patch_paths or wsi_path to save top patches")
    from openslide import OpenSlide

    slide = OpenSlide(str(wsi_path))
    for rank, idx in enumerate(order):
        x, y = int(coords[idx, 0]), int(coords[idx, 1])
        patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
        patch.save(
            output_dir / f"{rank + 1:02d}_{x}_{y}_score_{scores[idx]:.4f}.jpg",
            quality=95,
        )
    slide.close()
    print(f"[INFO] Extracted {len(order)} patches from WSI -> {output_dir}")


def _save_coolwarm_colorbar(colorbar_path: Path) -> None:
    """Save a standalone coolwarm colorbar with no tick numbers or labels."""
    colorbar_path = Path(colorbar_path)
    colorbar_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(0.6, 3.2))
    sm = cm.ScalarMappable(cmap="coolwarm", norm=Normalize(vmin=-1, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=ax)
    cbar.set_ticks([])
    cbar.ax.tick_params(labelleft=False, labelright=False, length=0)
    ext = colorbar_path.suffix.lower()
    if ext == ".pdf":
        fig.savefig(colorbar_path, format="pdf", dpi=150, bbox_inches="tight")
    else:
        fig.savefig(colorbar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Similarity colorbar saved: {colorbar_path}")


def plot_prototype_similarity(
    prototypes: np.ndarray,
    output_path: Path,
    class_names: Sequence[str],
    title: str = "Prototype Cosine Similarity",
    colorbar_path: Optional[Path] = None,
):
    """
    prototypes: (C, P, D)
    Draw C*P x C*P cosine similarity matrix to show prototype diversity.

    The matrix image has no title/tick labels/colorbar. The colorbar is
    written to a separate file (default: ``<output_dir>/similarity_colorbar.png``).
    ``title`` / ``class_names`` are kept for API compatibility; class boundary
    lines are retained as visual structure without text.
    """
    import torch.nn.functional as F
    import torch

    _ = title
    _ = class_names
    proto = torch.as_tensor(prototypes, dtype=torch.float32)
    c, p, d = proto.shape
    flat = F.normalize(proto.reshape(c * p, d), dim=-1)
    sim = (flat @ flat.t()).cpu().numpy()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax.axis("off")
    for i in range(1, c):
        ax.axhline(i * p - 0.5, color="k", lw=0.8)
        ax.axvline(i * p - 0.5, color="k", lw=0.8)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    if colorbar_path is None:
        colorbar_path = output_path.parent / "similarity_colorbar.png"
    colorbar_path = Path(colorbar_path)
    _save_coolwarm_colorbar(colorbar_path)

    print(f"[INFO] Prototype similarity saved: {output_path}")
