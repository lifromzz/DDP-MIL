"""Load DualBranchPrototypeMIL and run inference for visualization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import Tensor

from .longpath import path_exists, to_long_path
from .paths import DEFAULT_CHECKPOINT, DEFAULT_CONFIG, PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import DualBranchPrototypeMIL  # noqa: E402


def load_config(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    config_path = Path(config_path)
    if not path_exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(to_long_path(config_path), "r", encoding="utf-8") as f:
        return json.load(f)


def build_model_from_config(cfg: Dict[str, Any]) -> DualBranchPrototypeMIL:
    return DualBranchPrototypeMIL(
        input_dim=int(cfg.get("input_dim", 2048)),
        num_classes=int(cfg.get("nclass", 3)),
        embed_dim=int(cfg.get("embed_dim", 512)),
        attention_dim=int(cfg.get("attn_emb", 128)),
        num_prototypes=int(cfg.get("num_class_protos", 8)),
        prototype_temperature=float(cfg.get("proto_temp", 0.2)),
        prototype_topk_ratio=float(cfg.get("topk_ratio", 0.75)),
        use_bag_attention=bool(cfg.get("use_bag_attention", True)),
        use_feature_bag=bool(cfg.get("use_feature_bag", True)),
        use_feature_proto=bool(cfg.get("use_feature_proto", True)),
        use_frequency_bag=bool(cfg.get("use_frequency_bag", True)),
        use_frequency_proto=bool(cfg.get("use_frequency_proto", True)),
        frequency_representation=str(
            cfg.get("frequency_representation", "band_magnitude")
        ),
        num_frequency_bands=int(cfg.get("num_frequency_bands", 256)),
        fusion_temperature=float(cfg.get("fusion_temp", 0.01)),
        fusion_min_weight=float(cfg.get("fusion_min_weight", 0.01)),
        single_bag=True,
    )


def _unwrap_state_dict(obj: Any) -> Dict[str, Tensor]:
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        # already a flat state dict?
        if any(torch.is_tensor(v) for v in obj.values()):
            return obj
    raise ValueError("Unrecognized checkpoint format; expected state_dict/model dict")


def load_dual_branch_model(
    checkpoint: Optional[Path] = None,
    config_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> DualBranchPrototypeMIL:
    checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(config_path)
    model = build_model_from_config(cfg).to(device)

    if not path_exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Please sync `dual_branch_prototype_best_seed{{0..3}}.pth` into the "
            "checkpoint folder, or pass --checkpoint explicitly."
        )

    # Windows experiment paths exceed MAX_PATH; torch.load needs the extended form.
    raw = torch.load(to_long_path(checkpoint), map_location=device)
    state = _unwrap_state_dict(raw)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[INFO] Loaded checkpoint: {checkpoint}")
    if missing:
        print(f"[WARN] Missing keys ({len(missing)}): {missing[:8]} ...")
    if unexpected:
        print(f"[WARN] Unexpected keys ({len(unexpected)}): {unexpected[:8]} ...")
    model.eval()
    return model


@torch.no_grad()
def compute_prototype_presoftmax_scores(
    instance_features: Tensor,
    prototypes: Tensor,
) -> Tensor:
    """Cosine similarity to each prototype before attention softmax.

    Args:
        instance_features: (N, D) projected instance embeddings
        prototypes: (C, P, D)
    Returns:
        scores: (N, C*P)
    """
    import torch.nn.functional as F

    h = F.normalize(instance_features.float(), dim=-1)
    proto = F.normalize(prototypes.float(), dim=-1)
    return h @ proto.flatten(0, 1).t()


@torch.no_grad()
def run_inference(
    model: DualBranchPrototypeMIL,
    features: Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run one-bag inference and collect bag / prototype attentions.

    Visualization uses *pre-softmax* scores:
      - bag: gated-attention logits (`bag_scores`)
      - prototype: cosine similarity to prototypes (`prototype_scores`)
    Callers should min-max normalize these scores for heatmaps.
    """
    x = features.to(device)
    if x.dim() != 2:
        raise ValueError(f"Expected features (N, D), got {tuple(x.shape)}")
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
    out = model(x, batch)

    logits = out["logits"]
    probs = torch.softmax(logits, dim=-1)[0]
    pred = int(probs.argmax().item())

    result: Dict[str, Any] = {
        "logits": logits[0].detach().cpu(),
        "probs": probs.detach().cpu(),
        "pred_class": pred,
        "fusion_weights": out["fusion_weights"][0].detach().cpu(),
        "feature": None,
        "frequency": None,
    }

    for branch_name in ("feature", "frequency"):
        branch = out.get(branch_name)
        if branch is None:
            continue
        bag_weights = branch.get("bag_weights")
        bag_scores = branch.get("bag_scores")
        proto_attns = branch.get("prototype_attentions")
        proto_logits = branch.get("proto_logits")
        bag_logits = branch.get("bag_logits")
        instance_features = branch.get("instance_features")
        entry = {
            "bag_weights": None
            if bag_weights is None
            else bag_weights.detach().cpu().squeeze(-1),
            # pre-softmax gated-attention logits
            "bag_scores": None
            if bag_scores is None
            else bag_scores.detach().cpu().squeeze(-1),
            "prototype_attentions": None
            if not proto_attns
            else proto_attns[0].detach().cpu(),  # post-softmax (kept for reference)
            "prototype_scores": None,  # pre-softmax cosine similarity
            "proto_logits": None
            if proto_logits is None
            else proto_logits[0].detach().cpu(),
            "bag_logits": None
            if bag_logits is None
            else bag_logits[0].detach().cpu(),
            "instance_features": None
            if instance_features is None
            else instance_features.detach().cpu(),
            "prototypes": None,
        }
        branch_module = getattr(model, f"{branch_name}_branch", None)
        if branch_module is not None and branch_module.prototypes is not None:
            entry["prototypes"] = branch_module.prototypes.detach().cpu()
            if instance_features is not None:
                entry["prototype_scores"] = compute_prototype_presoftmax_scores(
                    instance_features.detach().cpu(),
                    entry["prototypes"],
                )
        result[branch_name] = entry

    return result
