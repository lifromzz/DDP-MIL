"""
Prototype attention / diversity visualization for DualBranchPrototypeMIL
=======================================================================
On the same WSI, visualize each class-prototype's attended regions and
prototype pairwise diversity (cosine similarity), analogous to DistMIL
routing maps.

Example:
  python Vis/prototype_attention/visualize_prototypes.py --slide TCGA-A3-3306-01Z-00-DX1
  python Vis/prototype_attention/visualize_prototypes.py --slide TCGA-A3-3306-01Z-00-DX1 --branch both --pred_only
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
from Vis.common.heatmap import (
    generate_jet_heatmap,
    generate_multi_color_map,
    normalize_scores,
    plot_prototype_similarity,
    save_top_patches,
)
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="DualBranchPrototypeMIL prototype attention regions"
    )  #"TCGA-A3-A8OU-01Z-00-DX1" TCGA-AK-3450-01Z-00-DX1 TCGA-B0-4822-01Z-00-DX1 TCGA-AL-3472-01Z-00-DX1
    parser.add_argument("--slide", type=str,default="TCGA-AL-3472-01Z-00-DX1")
    parser.add_argument("--subtype", type=str, default=None, choices=["KICH", "KIRC", "KIRP"])
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--feature-name", type=str, default=FEATURE_NAME)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--branch",
        type=str,
        default="both",
        choices=["feature", "frequency", "both"],
    )
    parser.add_argument(
        "--pred_only",
        action="store_true",
        help="Only draw prototypes of the predicted class (recommended)",
    )
    parser.add_argument(
        "--class_id",
        type=int,
        default=None,
        help="Force a class id for prototype maps (overrides --pred_only)",
    )
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--top_n", type=int, default=30)
    parser.add_argument("--save_pdf", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(VIS_ROOT / "output" / "prototype_attention"),
    )
    return parser.parse_args()


def reshape_proto_attention(attn: np.ndarray, num_classes: int, num_prototypes: int):
    """
    attn: (N, C*P) from PrototypeBranch._prototype_forward
    returns (N, C, P)
    """
    n, flat = attn.shape
    if flat != num_classes * num_prototypes:
        raise ValueError(
            f"Attention width {flat} != num_classes*num_prototypes "
            f"({num_classes}*{num_prototypes})"
        )
    return attn.reshape(n, num_classes, num_prototypes)


def visualize_branch(
    branch_name: str,
    branch_out: dict,
    coords,
    patch_paths,
    wsi_path: Path,
    out_dir: Path,
    pred_class: int,
    args,
    patch_size: int,
    ext: str,
):
    # Prefer pre-softmax prototype cosine similarities; fall back to post-softmax.
    scores_t = branch_out.get("prototype_scores") if branch_out else None
    if scores_t is None and branch_out is not None:
        scores_t = branch_out.get("prototype_attentions")
        if scores_t is not None:
            print(
                f"[WARN] {branch_name}: prototype_scores missing; "
                "falling back to post-softmax attentions"
            )
    if branch_out is None or scores_t is None:
        print(f"[WARN] No prototype scores for {branch_name}")
        return

    attn = scores_t.numpy()  # (N, C*P) pre-softmax similarities
    prototypes = branch_out.get("prototypes")
    if prototypes is None:
        print(f"[WARN] No prototype parameters for {branch_name}")
        num_classes = len(CLASS_NAMES)
        num_prototypes = attn.shape[1] // num_classes
    else:
        num_classes, num_prototypes, _ = prototypes.shape
        prototypes = prototypes.numpy()

    attn_3d = reshape_proto_attention(attn, num_classes, num_prototypes)
    branch_dir = out_dir / branch_name
    branch_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[INFO] {branch_name}: using pre-softmax prototype scores + "
        "per-prototype min-max normalization"
    )

    # Shared jet colorbar for this branch (heatmaps themselves have no bar/text).
    jet_colorbar = branch_dir / "jet_colorbar.png"

    # --- prototype diversity (similarity matrix, no text; colorbar separate) ---
    if prototypes is not None:
        plot_prototype_similarity(
            prototypes,
            branch_dir / f"prototype_similarity{ext if ext == '.png' else '.png'}",
            class_names=CLASS_NAMES,
            colorbar_path=branch_dir / "similarity_colorbar.png",
        )

    # decide which classes to draw
    if args.class_id is not None:
        class_ids = [args.class_id]
    elif args.pred_only:
        class_ids = [pred_class]
    else:
        class_ids = list(range(num_classes))

    for c in class_ids:
        class_name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"C{c}"
        class_dir = branch_dir / f"class_{c}_{class_name}"
        class_dir.mkdir(parents=True, exist_ok=True)
        class_scores = attn_3d[:, c, :]  # (N, P) pre-softmax
        # independent min-max per prototype channel
        class_scores_norm = normalize_scores(class_scores, independent_axis=0)

        # mixed multi-color map (legend saved as a separate file)
        generate_multi_color_map(
            class_scores_norm,
            coords,
            wsi_path,
            class_dir / f"proto_mixed_map{ext}",
            labels=[f"{class_name}-P{p}" for p in range(num_prototypes)],
            patch_size=patch_size,
            level=args.level,
            alpha=args.alpha,
            patch_paths=patch_paths,
        )

        # per-prototype jet maps + top patches
        for p in range(num_prototypes):
            scores = class_scores_norm[:, p]
            generate_jet_heatmap(
                scores,
                coords,
                wsi_path,
                class_dir / f"proto_{p}_jet{ext}",
                patch_size=patch_size,
                level=args.level,
                alpha=args.alpha,
                save_original=False,
                blue_base=True,
                patch_paths=patch_paths,
                already_normalized=True,
                colorbar_path=jet_colorbar,
            )
            save_top_patches(
                scores,
                coords,
                patch_paths,
                class_dir / f"proto_{p}_top{args.top_n}",
                top_n=args.top_n,
            )

        # class-level: max over prototypes on raw pre-softmax, then min-max
        class_agg = class_scores.max(axis=1)
        class_agg_norm = normalize_scores(class_agg)
        generate_jet_heatmap(
            class_agg_norm,
            coords,
            wsi_path,
            class_dir / f"class_max_proto{ext}",
            patch_size=patch_size,
            level=args.level,
            alpha=args.alpha,
            save_original=False,
            blue_base=True,
            patch_paths=patch_paths,
            already_normalized=True,
            colorbar_path=jet_colorbar,
        )

    # all-class winner map from pre-softmax similarities
    flat = attn  # (N, C*P)
    winner = flat.argmax(axis=1)
    winner_class = winner // num_prototypes
    class_onehot = np.zeros((attn.shape[0], num_classes), dtype=np.float64)
    class_onehot[np.arange(attn.shape[0]), winner_class] = flat.max(axis=1)
    # min-max per class channel happens inside generate_multi_color_map
    generate_multi_color_map(
        class_onehot,
        coords,
        wsi_path,
        branch_dir / f"winner_class_map{ext}",
        labels=[CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"C{i}" for i in range(num_classes)],
        patch_size=patch_size,
        level=args.level,
        alpha=args.alpha,
        patch_paths=patch_paths,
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

    model = load_dual_branch_model(
        checkpoint=Path(args.checkpoint),
        config_path=Path(args.config),
        device=device,
    )
    coords, features, patch_paths = load_coords_and_features(
        slide, device=device, extract=args.extract
    )
    patch_size = infer_level0_patch_size(coords, default=LEVEL0_PATCH_SIZE)
    result = run_inference(model, features, device)
    pred = result["pred_class"]
    probs = result["probs"].numpy()
    print(
        f"[INFO] Pred={CLASS_NAMES[pred]} ({pred})  "
        f"probs={np.array2string(probs, precision=3)}"
    )

    ext = ".pdf" if args.save_pdf else ".png"
    out_dir = Path(args.output_dir) / slide.slide_name
    out_dir.mkdir(parents=True, exist_ok=True)

    branches = []
    if args.branch in ("feature", "both"):
        branches.append("feature")
    if args.branch in ("frequency", "both"):
        branches.append("frequency")

    for name in branches:
        visualize_branch(
            name,
            result.get(name),
            coords,
            patch_paths,
            slide.wsi_path,
            out_dir,
            pred_class=pred,
            args=args,
            patch_size=patch_size,
            ext=ext,
        )

    with (out_dir / "prediction.txt").open("w", encoding="utf-8") as f:
        f.write(f"slide={slide.slide_name}\n")
        f.write(f"subtype={slide.subtype}\n")
        f.write(f"gt_label={slide.label}\n")
        f.write(f"pred_class={pred} ({CLASS_NAMES[pred]})\n")
        f.write(f"probs={probs.tolist()}\n")
        f.write(f"checkpoint={args.checkpoint}\n")
    print(f"[INFO] Done. Outputs in {out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # default: focus on predicted-class prototypes
    args = parse_args()
    if args.class_id is None and not args.pred_only:
        # keep default behavior readable: pred_only unless user asks for all
        args.pred_only = True
    run(args)
