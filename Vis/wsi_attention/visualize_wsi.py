"""
WSI bag-level attention heatmaps for DualBranchPrototypeMIL
===========================================================
Always draws three bag-level attention heatmaps on the same WSI:

  1. Spatial  (feature-branch bag scores)
  2. Frequency (frequency-branch bag scores)
  3. Fusion   (weighted mixture of both branches)

Scores are pre-softmax logits, then min-max normalized to [0, 1].

Example:
  python Vis/wsi_attention/visualize_wsi.py --slide TCGA-A3-3306-01Z-00-DX1
  python Vis/wsi_attention/visualize_wsi.py --slide TCGA-KL-8329-01Z-00-DX1 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
VIS_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = VIS_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(VIS_ROOT))

from Vis.common.features import infer_level0_patch_size, load_coords_and_features
from Vis.common.heatmap import generate_jet_heatmap, normalize_scores, save_top_patches
from Vis.common.model_utils import load_dual_branch_model, run_inference
from Vis.common.paths import (
    CLASS_NAMES,
    DATASET_ROOT,
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    FEATURE_NAME,
    LEVEL0_PATCH_SIZE,
)
from Vis.common.resolve import resolve_slide

# Fixed triple: spatial / frequency / fusion bag heatmaps
HEATMAP_SPECS = (
    {
        "key": "spatial",
        "file_stem": "spatial_bag_attention",
        "title": "Spatial-domain bag attention (feature branch)",
    },
    {
        "key": "frequency",
        "file_stem": "frequency_bag_attention",
        "title": "Frequency-domain bag attention",
    },
    {
        "key": "fusion",
        "file_stem": "fusion_bag_attention",
        "title": "Fused bag attention",
    },
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Draw three bag-level attention heatmaps: "
            "spatial, frequency, and fusion"
        )
    )
    parser.add_argument(
        "--slide",
        type=str,
        default="TCGA-A3-A8OU-01Z-00-DX1", #"TCGA-A3-A8OU-01Z-00-DX1" TCGA-AK-3450-01Z-00-DX1 TCGA-B0-4822-01Z-00-DX1 TCGA-AL-3472-01Z-00-DX1
        help="Slide short name or SVS filename",
    )
    parser.add_argument(
        "--subtype", type=str, default=None, choices=["KICH", "KIRC", "KIRP"]
    )
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--feature-name", type=str, default=FEATURE_NAME)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--extract", action="store_true", help="Extract features with BT ResNet50"
    )
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--save_pdf", action="store_true")
    parser.add_argument(
        "--skip_top_patches",
        action="store_true",
        help="Do not export top/bottom patches",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(VIS_ROOT / "output" / "wsi_attention"),
    )
    return parser.parse_args()


def _bag_scores(branch_out):
    """Pre-softmax bag attention logits."""
    if branch_out is None:
        return None
    scores = branch_out.get("bag_scores")
    if scores is None:
        scores = branch_out.get("bag_weights")
    if scores is None:
        return None
    return np.asarray(scores.numpy(), dtype=np.float64)


def _fusion_bag_scores(result):
    """Fuse spatial and frequency pre-softmax bag scores."""
    feat = _bag_scores(result.get("feature"))
    freq = _bag_scores(result.get("frequency"))
    fw = result["fusion_weights"].numpy()
    w_feat = float(fw[0].mean()) if fw.ndim == 2 else float(fw[0])
    w_freq = float(fw[1].mean()) if fw.ndim == 2 else float(fw[1])
    print(
        f"[INFO] Fusion weights: spatial(feature)={w_feat:.4f}, "
        f"frequency={w_freq:.4f}"
    )
    if feat is None and freq is None:
        return None
    if feat is None:
        return freq
    if freq is None:
        return feat
    return w_feat * feat + w_freq * freq


def collect_three_bag_maps(result):
    """
    Build the three required bag-level score maps.

    Returns ordered dict-like list of (spec, raw_scores).
    """
    spatial = _bag_scores(result.get("feature"))
    frequency = _bag_scores(result.get("frequency"))
    fusion = _fusion_bag_scores(result)
    scores = {
        "spatial": spatial,
        "frequency": frequency,
        "fusion": fusion,
    }
    return [(spec, scores[spec["key"]]) for spec in HEATMAP_SPECS]


def draw_bag_heatmap(
    raw_scores,
    spec,
    coords,
    patch_paths,
    wsi_path,
    out_root: Path,
    slide_name: str,
    patch_size: int,
    pred: int,
    args,
    save_original: bool,
    ext: str,
):
    if raw_scores is None:
        print(f"[WARN] Missing scores for {spec['key']}, skip")
        return

    attn_norm = normalize_scores(raw_scores)
    print(
        f"[INFO] {spec['key']}: "
        f"raw[{raw_scores.min():.4f}, {raw_scores.max():.4f}] "
        f"-> min-max[{attn_norm.min():.4f}, {attn_norm.max():.4f}]"
    )

    out_path = out_root / f"{slide_name}_{spec['file_stem']}{ext}"
    title = (
        f"{spec['title']} (pre-softmax, min-max) | pred={CLASS_NAMES[pred]}"
    )
    generate_jet_heatmap(
        attn_norm,
        coords,
        wsi_path,
        out_path,
        patch_size=patch_size,
        level=args.level,
        alpha=args.alpha,
        title=title,
        save_original=save_original,
        patch_paths=patch_paths,
        already_normalized=True,
    )

    if not args.skip_top_patches:
        save_top_patches(
            attn_norm,
            coords,
            patch_paths,
            out_root / f"{spec['key']}_top{args.top_n}",
            top_n=args.top_n,
        )
        save_top_patches(
            -attn_norm,
            coords,
            patch_paths,
            out_root / f"{spec['key']}_bottom{args.top_n}",
            top_n=args.top_n,
            prefix="bottom",
        )


def run(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    slide = resolve_slide(
        args.slide,
        dataset_root=Path(args.dataset_root),
        feature_name=args.feature_name,
        preferred_subtype=args.subtype,
    )
    print(
        f"[INFO] slide={slide.slide_name} subtype={slide.subtype} "
        f"label={slide.label} ({slide.category_name})"
    )
    print(f"[INFO] WSI: {slide.wsi_path}")
    print(f"[INFO] Patches: {slide.patch_dir}")
    print(f"[INFO] Features: {slide.feature_path}")
    print(
        "[INFO] Will draw 3 bag heatmaps: "
        "spatial(feature) / frequency / fusion"
    )

    model = load_dual_branch_model(
        checkpoint=Path(args.checkpoint),
        config_path=Path(args.config),
        device=device,
    )
    coords, features, patch_paths = load_coords_and_features(
        slide, device=device, extract=args.extract
    )
    patch_size = infer_level0_patch_size(coords, default=LEVEL0_PATCH_SIZE)
    print(f"[INFO] Approximate level-0 patch size: {patch_size}")

    result = run_inference(model, features, device)
    pred = result["pred_class"]
    probs = result["probs"].numpy()
    print(
        f"[INFO] Pred={CLASS_NAMES[pred]} ({pred})  "
        f"probs={np.array2string(probs, precision=3)}"
    )
    if slide.label is not None:
        print(f"[INFO] GT={CLASS_NAMES[slide.label]} ({slide.label})")

    ext = ".pdf" if args.save_pdf else ".png"
    out_root = Path(args.output_dir) / slide.slide_name
    out_root.mkdir(parents=True, exist_ok=True)

    triple = collect_three_bag_maps(result)
    for i, (spec, raw) in enumerate(triple):
        draw_bag_heatmap(
            raw,
            spec,
            coords,
            patch_paths,
            slide.wsi_path,
            out_root,
            slide.slide_name,
            patch_size,
            pred,
            args,
            save_original=(i == 0),
            ext=ext,
        )

    meta_path = out_root / "prediction.txt"
    with meta_path.open("w", encoding="utf-8") as f:
        f.write(f"slide={slide.slide_name}\n")
        f.write(f"subtype={slide.subtype}\n")
        f.write(f"gt_label={slide.label}\n")
        f.write(f"pred_class={pred} ({CLASS_NAMES[pred]})\n")
        f.write(f"probs={probs.tolist()}\n")
        f.write(f"checkpoint={args.checkpoint}\n")
        f.write("heatmaps=spatial,frequency,fusion\n")
        f.write("score=pre-softmax bag_scores + min-max\n")
    print(f"[INFO] Done. Three heatmaps saved under {out_root}")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(parse_args())
