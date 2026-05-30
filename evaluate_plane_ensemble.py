"""Evaluate an axial+sagittal ensemble for MRNet exam-level classification.

The script loads two trained checkpoints for the same model family, one trained on
axial volumes and one trained on sagittal volumes. It averages predicted
probabilities exam-by-exam and reports AUROC, accuracy, sensitivity, and
specificity.

Examples:
    python3 evaluate_plane_ensemble.py \
      --model unet \
      --axial-checkpoint /scratch/users/alee0101/mrnet_checkpoints/unet_acl_axial_best.pt \
      --sagittal-checkpoint /scratch/users/alee0101/mrnet_checkpoints/unet_acl_sagittal_best.pt \
      --data-root kneedata
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from config import DEFAULT_SEED, ROOT_DIR, SPLITS_JSON, get_device, set_seed
from dataset import MRNetVolumeDataset


def collate_exams(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "volume": torch.stack([b["volume"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "exam_id": [b["exam_id"] for b in batch],
    }


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_model(model_name: str, ckpt: dict[str, Any]) -> nn.Module:
    ckpt_args = ckpt.get("args", {}) or {}

    if model_name == "unet":
        from train_unet import UNetSliceClassifier

        return UNetSliceClassifier(
            base_channels=int(ckpt_args.get("base_channels", 16)),
            dropout_p=float(ckpt_args.get("dropout", 0.25)),
        )

    if model_name == "transunet":
        from train_transunet import TransUNetSliceClassifier

        return TransUNetSliceClassifier(
            base_channels=int(ckpt_args.get("base_channels", 12)),
            transformer_dim=int(ckpt_args.get("transformer_dim", 192)),
            transformer_layers=int(ckpt_args.get("transformer_layers", 2)),
            transformer_heads=int(ckpt_args.get("transformer_heads", 4)),
            token_grid=int(ckpt_args.get("token_grid", 8)),
            dropout_p=float(ckpt_args.get("dropout", 0.25)),
        )

    if model_name == "slice_transformer":
        from train_slice_transformer import SliceAttentionTransformer

        return SliceAttentionTransformer(
            embed_dim=int(ckpt_args.get("embed_dim", 256)),
            transformer_layers=int(ckpt_args.get("transformer_layers", 2)),
            transformer_heads=int(ckpt_args.get("transformer_heads", 4)),
            dropout_p=float(ckpt_args.get("dropout", 0.25)),
            max_slices=int(ckpt_args.get("max_slices", 64)),
        )

    if model_name == "resnet_attention_transformer":
        from train_resnet_attention_transformer import ResNetAttentionTransformer

        return ResNetAttentionTransformer(
            embed_dim=int(ckpt_args.get("embed_dim", 512)),
            transformer_layers=int(ckpt_args.get("transformer_layers", 2)),
            transformer_heads=int(ckpt_args.get("transformer_heads", 8)),
            dropout_p=float(ckpt_args.get("dropout", 0.25)),
            max_slices=int(ckpt_args.get("max_slices", 64)),
            # Checkpoint state dict already contains the trained weights. Avoid
            # downloading pretrained weights during evaluation.
            pretrained=False,
        )

    raise ValueError(f"Unknown model: {model_name}")


def load_model(model_name: str, checkpoint_path: Path, device: torch.device) -> nn.Module:
    ckpt = load_checkpoint(checkpoint_path)
    model = build_model(model_name, ckpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for batch in loader:
        volume = batch["volume"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        logits = model(volume, mask)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        labels = batch["label"].cpu().numpy()
        for exam_id, label, prob in zip(batch["exam_id"], labels, probs):
            out[str(exam_id)] = {"label": float(label), "prob": float(prob)}
    return out


def metrics_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    labels_i = labels.astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels_i, preds, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels_i, preds)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    auc = float("nan")
    best_threshold = 0.5
    if len(np.unique(labels.astype(np.int64))) >= 2:
        auc = float(roc_auc_score(labels, probs))
        fpr, tpr, thresholds = roc_curve(labels, probs)
        best_idx = int(np.argmax(tpr - fpr))
        best_threshold = float(thresholds[best_idx])
    return {
        "auc": auc,
        "at_0.5": metrics_at_threshold(labels, probs, 0.5),
        "at_youden_threshold": metrics_at_threshold(labels, probs, best_threshold),
    }


def make_loader(
    subset: str,
    plane: str,
    task: str,
    data_root: Path,
    splits: Path,
    spatial_size: tuple[int, int],
    max_slices: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    dataset = MRNetVolumeDataset(
        subset,  # type: ignore[arg-type]
        plane=plane,
        task=task,  # type: ignore[arg-type]
        splits_path=splits,
        root=data_root,
        spatial_size=spatial_size,
        max_slices=max_slices,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_exams,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate axial+sagittal MRNet ensemble")
    parser.add_argument(
        "--model",
        choices=("unet", "transunet", "slice_transformer", "resnet_attention_transformer"),
        required=True,
    )
    parser.add_argument("--task", choices=("acl", "meniscus"), default="acl")
    parser.add_argument("--subset", choices=("val", "test"), default="val")
    parser.add_argument("--axial-checkpoint", type=Path, required=True)
    parser.add_argument("--sagittal-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "kneedata")
    parser.add_argument("--splits", type=Path, default=SPLITS_JSON)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--spatial-size", type=int, default=256)
    parser.add_argument("--max-slices", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(prefer_cuda=not args.cpu)
    data_root = args.data_root.expanduser().resolve()

    axial_model = load_model(args.model, args.axial_checkpoint.expanduser(), device)
    sagittal_model = load_model(args.model, args.sagittal_checkpoint.expanduser(), device)

    spatial_size = (args.spatial_size, args.spatial_size)
    axial_loader = make_loader(
        args.subset,
        "axial",
        args.task,
        data_root,
        args.splits,
        spatial_size,
        args.max_slices,
        args.batch_size,
        args.num_workers,
        device,
    )
    sagittal_loader = make_loader(
        args.subset,
        "sagittal",
        args.task,
        data_root,
        args.splits,
        spatial_size,
        args.max_slices,
        args.batch_size,
        args.num_workers,
        device,
    )

    axial_pred = predict(axial_model, axial_loader, device)
    sagittal_pred = predict(sagittal_model, sagittal_loader, device)
    common_ids = sorted(set(axial_pred) & set(sagittal_pred))
    if not common_ids:
        raise RuntimeError("No overlapping exam IDs between axial and sagittal predictions.")

    labels = np.array([axial_pred[eid]["label"] for eid in common_ids], dtype=np.float32)
    axial_probs = np.array([axial_pred[eid]["prob"] for eid in common_ids], dtype=np.float32)
    sagittal_probs = np.array([sagittal_pred[eid]["prob"] for eid in common_ids], dtype=np.float32)
    ensemble_probs = (axial_probs + sagittal_probs) / 2.0

    result: dict[str, Any] = {
        "model": args.model,
        "task": args.task,
        "subset": args.subset,
        "n_exams": len(common_ids),
        "axial_checkpoint": str(args.axial_checkpoint),
        "sagittal_checkpoint": str(args.sagittal_checkpoint),
        "axial": compute_metrics(labels, axial_probs),
        "sagittal": compute_metrics(labels, sagittal_probs),
        "axial_sagittal_mean_ensemble": compute_metrics(labels, ensemble_probs),
    }

    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"saved_results={args.output}")


if __name__ == "__main__":
    main()
