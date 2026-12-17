"""Train and evaluate DDP-MIL (DualBranchPrototypeMIL)."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor, nn
from tqdm import tqdm

from config import DATASET_FEATURES, get_dataset_config
from data import FeatureStore, iterate_bags
from model import DualBranchPrototypeMIL, PATHWAY_NAMES


if hasattr(argparse, "BooleanOptionalAction"):
    BooleanOptionalAction = argparse.BooleanOptionalAction
else:
    class BooleanOptionalAction(argparse.Action):
        """Python 3.8-compatible --flag/--no-flag action."""

        def __init__(self, option_strings, dest, default=None, **kwargs):
            expanded = []
            for option in option_strings:
                expanded.append(option)
                if option.startswith("--"):
                    expanded.append(f"--no-{option[2:]}")
            super().__init__(expanded, dest, nargs=0, default=default, **kwargs)

        def __call__(self, parser, namespace, values, option_string=None):
            del parser, values
            setattr(namespace, self.dest, not option_string.startswith("--no-"))


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def class_weights(labels: Sequence[int], num_classes: int, device: torch.device) -> Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float().clamp_min(1)
    weights = counts.sum() / (counts * num_classes)
    return (weights / weights.mean()).to(device)


def compute_metrics(probabilities: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    predictions = probabilities.argmax(1)
    metrics = {
        "acc": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, average="macro", zero_division=0),
    }
    try:
        if probabilities.shape[1] == 2:
            metrics["auc"] = roc_auc_score(labels, probabilities[:, 1])
        else:
            metrics["auc"] = roc_auc_score(
                labels, probabilities, average="macro", multi_class="ovr"
            )
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def branch_logits(output: Dict[str, object]) -> Dict[str, Tensor]:
    logits: Dict[str, Tensor] = {"fusion": output["logits"]}
    assert isinstance(output["logits"], Tensor)
    feature, frequency = output["feature"], output["frequency"]
    if feature is not None:
        assert isinstance(feature, dict)
        if isinstance(feature.get("logits"), Tensor):
            logits["feature"] = feature["logits"]
        if isinstance(feature.get("bag_logits"), Tensor):
            logits["feature_bag"] = feature["bag_logits"]
        if isinstance(feature.get("proto_logits"), Tensor):
            logits["feature_proto"] = feature["proto_logits"]
    if frequency is not None:
        assert isinstance(frequency, dict)
        if isinstance(frequency.get("logits"), Tensor):
            logits["frequency"] = frequency["logits"]
        if isinstance(frequency.get("bag_logits"), Tensor):
            logits["frequency_bag"] = frequency["bag_logits"]
        if isinstance(frequency.get("proto_logits"), Tensor):
            logits["frequency_proto"] = frequency["proto_logits"]
    return logits


def total_loss(
    model: DualBranchPrototypeMIL,
    output: Dict[str, object],
    labels: Tensor,
    criterion: nn.Module,
    args: argparse.Namespace,
) -> Tensor:
    logits = branch_logits(output)
    loss = criterion(logits["fusion"], labels)
    enabled = []
    if getattr(args, "use_feature_bag", True) or getattr(args, "use_feature_proto", True):
        enabled.append("feature")
    if getattr(args, "use_frequency_bag", True) or getattr(args, "use_frequency_proto", True):
        enabled.append("frequency")
    scale = 1.0 / len(enabled)
    path_flags = {
        "feature": (
            getattr(args, "use_feature_bag", True),
            getattr(args, "use_feature_proto", True),
        ),
        "frequency": (
            getattr(args, "use_frequency_bag", True),
            getattr(args, "use_frequency_proto", True),
        ),
    }
    for branch_name in enabled:
        use_bag, use_proto = path_flags[branch_name]
        if use_bag and output[branch_name]["bag_logits"] is not None:
            loss = loss + args.bag_loss_weight * criterion(
                output[branch_name]["bag_logits"], labels
            ) * scale
        if use_proto and output[branch_name]["proto_logits"] is not None:
            loss = loss + args.proto_ce_weight * criterion(
                output[branch_name]["proto_logits"], labels
            ) * scale
    if args.proto_push_weight != 0 and (
        getattr(args, "use_feature_proto", True)
        or getattr(args, "use_frequency_proto", True)
    ):
        loss = loss + args.proto_push_weight * model.prototype_diversity_loss()
    return loss


@torch.no_grad()
def evaluate(
    model: DualBranchPrototypeMIL,
    bags: Sequence[Tensor],
    frequency_bags: Sequence[Tensor],
    labels: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
    calibrate_fusion: bool = False,
):
    model.eval()
    collected: Dict[str, List[np.ndarray]] = {
        "fusion": [],
        "feature": [],
        "frequency": [],
        "feature_bag": [],
        "feature_proto": [],
        "frequency_bag": [],
        "frequency_proto": [],
    }
    true_labels: List[np.ndarray] = []
    pathway_weights_list: List[np.ndarray] = []
    for data in iterate_bags(
        bags,
        frequency_bags,
        labels,
        args.test_batch_size,
        device,
        random_order=False,
    ):
        output = model(data["x"], data["batch"], data["frequency_x"])
        for name, logits in branch_logits(output).items():
            collected[name].append(torch.softmax(logits, 1).cpu().numpy())
        p_weights = output["pathway_fusion_weights"]
        assert isinstance(p_weights, Tensor)
        pathway_weights_list.append(p_weights.cpu().numpy())
        true_labels.append(data["y"].cpu().numpy())

    label_array = np.concatenate(true_labels)
    probabilities = {
        name: np.concatenate(values)
        for name, values in collected.items()
        if values
    }
    metrics = {
        name: compute_metrics(probs, label_array)
        for name, probs in probabilities.items()
    }

    if calibrate_fusion:
        pathway_scores = {
            name: metrics[name][args.selection_metric]
            for name in PATHWAY_NAMES
            if name in metrics
        }
        calibrated = model.calibrate_fusion_weights(
            pathway_scores,
            temperature=args.fusion_temp,
            min_weight=args.fusion_min_weight,
        ).detach().cpu().numpy()

        fused_probs = None
        for idx, name in enumerate(PATHWAY_NAMES):
            if name not in probabilities:
                continue
            term = calibrated[idx] * probabilities[name]
            fused_probs = term if fused_probs is None else (fused_probs + term)
        assert fused_probs is not None
        probabilities["fusion"] = fused_probs
        metrics["fusion"] = compute_metrics(probabilities["fusion"], label_array)
        pathway_weight_array = np.broadcast_to(
            calibrated.reshape(1, 4),
            (len(label_array), 4),
        ).copy()
    else:
        pathway_weight_array = np.concatenate(pathway_weights_list)
    return metrics, probabilities, label_array, pathway_weight_array


def resolve_config(args: argparse.Namespace):
    """Combine built-in metadata with user-supplied path overrides."""
    return get_dataset_config(
        args.dataset,
        args.feature_name,
        feature_dir=args.feature_dir,
        split_path=args.split_path,
        data_root=args.data_root,
        split_root=args.split_root,
        input_dim=args.input_dim,
        num_classes=args.num_classes,
        num_splits=args.num_splits,
    )


def run_split(args: argparse.Namespace, split_id: int) -> List[Dict[str, object]]:
    config = resolve_config(args)
    fix_seed(args.seed + split_id)
    device = torch.device(args.device)
    train_sheet, val_sheet, test_sheet = config.sheet_names(split_id)
    store = FeatureStore(
        config.feature_dir,
        config.split_path,
        (train_sheet, val_sheet, test_sheet),
        stage=args.stage,
        device=device,
        input_dim=config.input_dim,
        frequency_representation=args.frequency_representation,
        num_frequency_bands=args.num_frequency_bands,
    )
    train_bags, train_frequency_bags, train_labels = store.get_split(
        train_sheet, args.min_patches
    )
    val_bags, val_frequency_bags, val_labels = store.get_split(
        val_sheet, args.min_patches
    )
    test_bags, test_frequency_bags, test_labels = store.get_split(
        test_sheet, args.min_patches
    )

    model = DualBranchPrototypeMIL(
        input_dim=config.input_dim,
        num_classes=config.num_classes,
        embed_dim=args.embed_dim,
        attention_dim=args.attention_dim,
        num_prototypes=args.num_prototypes,
        prototype_temperature=args.prototype_temperature,
        prototype_topk_ratio=args.prototype_topk_ratio,
        use_bag_attention=args.use_bag_attention,
        use_feature_bag=args.use_feature_bag,
        use_feature_proto=args.use_feature_proto,
        use_frequency_bag=args.use_frequency_bag,
        use_frequency_proto=args.use_frequency_proto,
        frequency_representation=args.frequency_representation,
        num_frequency_bands=args.num_frequency_bands,
        fusion_temperature=args.fusion_temp,
        fusion_min_weight=args.fusion_min_weight,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_labels, config.num_classes, device)
    )
    run_dir = args.output_dir / config.name / config.feature_name / f"split_{split_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pth"
    best_value, stale_epochs = -float("inf"), 0
    accum_steps = max(1, int(args.gradient_accumulation))

    for epoch in range(args.epochs):
        model.train()
        losses = []
        optimizer.zero_grad()
        batches = list(
            iterate_bags(
                train_bags,
                train_frequency_bags,
                train_labels,
                args.train_batch_size,
                device,
                sample_instances=args.train_sample_instances,
            )
        )
        num_batches = len(batches)
        for step, data in enumerate(
            tqdm(batches, desc=f"split {split_id} epoch {epoch + 1}", leave=False),
            start=1,
        ):
            output = model(data["x"], data["batch"], data["frequency_x"])
            loss = total_loss(model, output, data["y"], criterion, args)
            (loss / accum_steps).backward()
            losses.append(loss.item())
            if step % accum_steps == 0 or step == num_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad()

        val_metrics, _, _, _ = evaluate(
            model,
            val_bags,
            val_frequency_bags,
            val_labels,
            args,
            device,
            calibrate_fusion=True,
        )
        value = val_metrics["fusion"][args.selection_metric]
        if np.isnan(value):
            value = -float("inf")
        print(
            f"split={split_id} epoch={epoch + 1} loss={np.mean(losses):.4f} "
            f"val_acc={val_metrics['fusion']['acc']:.4f} "
            f"val_auc={val_metrics['fusion']['auc']:.4f}"
        )
        if not checkpoint_path.exists() or value > best_value:
            best_value, stale_epochs = value, 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "metric": best_value},
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs > args.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    metrics, probabilities, labels, pathway_weights = evaluate(
        model,
        test_bags,
        test_frequency_bags,
        test_labels,
        args,
        device,
        calibrate_fusion=False,
    )
    prediction_frame = pd.DataFrame(
        {
            "label": labels,
            "fusion_prediction": probabilities["fusion"].argmax(1),
            "feature_bag_fusion_weight": pathway_weights[:, 0],
            "feature_proto_fusion_weight": pathway_weights[:, 1],
            "frequency_bag_fusion_weight": pathway_weights[:, 2],
            "frequency_proto_fusion_weight": pathway_weights[:, 3],
            "feature_fusion_weight": pathway_weights[:, 0] + pathway_weights[:, 1],
            "frequency_fusion_weight": pathway_weights[:, 2] + pathway_weights[:, 3],
        }
    )
    for branch in ("feature", "frequency", *PATHWAY_NAMES):
        if branch in probabilities:
            prediction_frame[f"{branch}_prediction"] = probabilities[branch].argmax(1)
    for branch, probs in probabilities.items():
        for class_id in range(config.num_classes):
            prediction_frame[f"{branch}_prob_{class_id}"] = probs[:, class_id]
    prediction_frame.to_csv(run_dir / "test_predictions.csv", index=False)

    rows = []
    for branch, values in metrics.items():
        row: Dict[str, object] = {
            "dataset": config.name,
            "feature": config.feature_name,
            "split": split_id,
            "branch": branch,
        }
        row.update(values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / "test_metrics.csv", index=False)
    model_config = {
        "input_dim": config.input_dim,
        "nclass": config.num_classes,
        "embed_dim": args.embed_dim,
        "attn_emb": args.attention_dim,
        "num_class_protos": args.num_prototypes,
        "proto_temp": args.prototype_temperature,
        "topk_ratio": args.prototype_topk_ratio,
        "use_bag_attention": args.use_bag_attention,
        "use_feature_bag": args.use_feature_bag,
        "use_feature_proto": args.use_feature_proto,
        "use_frequency_bag": args.use_frequency_bag,
        "use_frequency_proto": args.use_frequency_proto,
        "frequency_representation": args.frequency_representation,
        "num_frequency_bands": args.num_frequency_bands,
        "fusion_temp": args.fusion_temp,
        "fusion_min_weight": args.fusion_min_weight,
    }
    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate DDP-MIL on precomputed WSI features."
    )
    parser.add_argument("--dataset", choices=DATASET_FEATURES, default="TCGA_RCC")
    parser.add_argument("--feature-name", default=None)
    paths = parser.add_argument_group("data paths")
    paths.add_argument(
        "--feature-dir",
        type=Path,
        default=None,
        help="Directory containing one .pt feature file per slide",
    )
    paths.add_argument(
        "--split-path",
        type=Path,
        default=None,
        help="Excel split file or directory containing split CSV files",
    )
    paths.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Fallback layout: DATA_ROOT/DATASET/FEATURE_NAME",
    )
    paths.add_argument(
        "--split-root",
        type=Path,
        default=Path("splits"),
        help="Fallback root containing dataset split files",
    )
    paths.add_argument("--input-dim", type=int, default=None)
    paths.add_argument("--num-classes", type=int, default=None)
    paths.add_argument("--num-splits", type=int, default=None)
    parser.add_argument("--split", type=int, default=-1, help="-1 runs every configured split")
    parser.add_argument("--stage", default="l3")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--attention-dim", type=int, default=128)
    parser.add_argument("--num-prototypes", type=int, default=8)
    parser.add_argument("--prototype-temperature", type=float, default=0.2)
    parser.add_argument("--prototype-topk-ratio", type=float, default=0.75)
    parser.add_argument(
        "--use-bag-attention",
        default=True,
        action=BooleanOptionalAction,
    )
    parser.add_argument(
        "--use-feature-bag",
        default=True,
        action=BooleanOptionalAction,
    )
    parser.add_argument(
        "--use-feature-proto",
        default=True,
        action=BooleanOptionalAction,
    )
    parser.add_argument(
        "--use-frequency-bag",
        default=True,
        action=BooleanOptionalAction,
    )
    parser.add_argument(
        "--use-frequency-proto",
        default=True,
        action=BooleanOptionalAction,
    )
    parser.add_argument(
        "--frequency-representation",
        choices=("real_imag", "magnitude", "band_magnitude"),
        default="band_magnitude",
    )
    parser.add_argument("--num-frequency-bands", type=int, default=256)
    parser.add_argument("--fusion-temp", type=float, default=0.01)
    parser.add_argument("--fusion-min-weight", type=float, default=0.01)
    parser.add_argument("--bag-loss-weight", type=float, default=0.5)
    parser.add_argument("--proto-ce-weight", type=float, default=0.5)
    parser.add_argument("--proto-push-weight", type=float, default=0.05)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=12)
    parser.add_argument("--test-batch-size", type=int, default=1)
    parser.add_argument(
        "--train-sample-instances",
        type=int,
        default=0,
        help="0 keeps every instance in each bag without sampling",
    )
    parser.add_argument("--min-patches", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--selection-metric", choices=("acc", "auc", "f1"), default="auc")
    args = parser.parse_args()
    if args.feature_name is None:
        args.feature_name = DATASET_FEATURES[args.dataset][0]
    return args


def main() -> None:
    args = parse_args()
    config = resolve_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "last_config.json").open("w", encoding="utf-8") as file:
        json.dump({key: str(value) for key, value in vars(args).items()}, file, indent=2)
    split_ids = range(config.num_splits) if args.split < 0 else (args.split,)
    rows = []
    for split_id in split_ids:
        if not 0 <= split_id < config.num_splits:
            raise ValueError(f"split must be between 0 and {config.num_splits - 1}")
        rows.extend(run_split(args, split_id))
    frame = pd.DataFrame(rows)
    summary = frame.groupby("branch")[["acc", "auc", "f1", "precision", "recall"]].agg(
        ["mean", "std"]
    )
    summary.to_csv(args.output_dir / config.name / config.feature_name / "summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
