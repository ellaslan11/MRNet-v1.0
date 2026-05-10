"""Train MRNet baseline: AlexNet per-slice + global max-pool (binary ACL or meniscus)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.models import AlexNet_Weights

from config import DEFAULT_SEED, ROOT_DIR, SPLITS_JSON, get_device, set_seed
from dataset import MRNetVolumeDataset
from models.baseline import MRNetBaselineAlexNet


def collate_exams(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "volume": torch.stack([b["volume"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "exam_id": [b["exam_id"] for b in batch],
    }


def _auc_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels).astype(np.int64)
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    all_labels: list[float] = []
    all_scores: list[float] = []
    for batch in loader:
        vol = batch["volume"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
        logits = model(vol, mask)
        loss = criterion(logits, y)
        losses.append(float(loss.item()))
        probs = torch.sigmoid(logits).squeeze(1)
        all_labels.extend(batch["label"].cpu().numpy().tolist())
        all_scores.extend(probs.cpu().numpy().tolist())
    auc = _auc_binary(np.array(all_labels), np.array(all_scores))
    return float(np.mean(losses)), auc


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in tqdm(loader, desc="train", leave=False):
        vol = batch["volume"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        logits = model(vol, mask)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def count_positives(dataset: MRNetVolumeDataset) -> tuple[int, int]:
    key = dataset.label_key
    n_pos = sum(int(r[key]) for r in dataset._records)
    return n_pos, len(dataset._records) - n_pos


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MRNet baseline (AlexNet + max-pool slices)")
    p.add_argument("--task", choices=("acl", "meniscus"), default="acl")
    p.add_argument("--plane", default="sagittal")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--splits", type=Path, default=SPLITS_JSON)
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT_DIR / "checkpoints")
    p.add_argument("--imagenet-init", action="store_true", help="Initialize from ImageNet AlexNet (first conv averaged to 1 ch)")
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(prefer_cuda=not args.cpu)

    train_ds = MRNetVolumeDataset("train", plane=args.plane, task=args.task, splits_path=args.splits)
    val_ds = MRNetVolumeDataset("val", plane=args.plane, task=args.task, splits_path=args.splits)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_exams,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_exams,
    )

    n_pos, n_neg = count_positives(train_ds)
    pos_weight = torch.tensor([max(n_neg, 1) / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    weights = AlexNet_Weights.IMAGENET1K_V1 if args.imagenet_init else None
    model = MRNetBaselineAlexNet(weights=weights)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"baseline_{args.task}_{args.plane}_best.pt"
    ckpt_path = args.checkpoint_dir / ckpt_name
    metrics_path = args.checkpoint_dir / f"baseline_{args.task}_{args.plane}_metrics.json"

    best_auc = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
        val_loss, val_auc = evaluate(model, val_loader, device, criterion)
        scheduler.step(val_auc)
        history.append(
            {"epoch": float(epoch), "train_loss": tr_loss, "val_loss": val_loss, "val_auc": val_auc}
        )
        print(
            f"Epoch {epoch}/{args.epochs}  train_loss={tr_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_auc={val_auc:.4f}"
        )
        if val_auc == val_auc and val_auc > best_auc:
            best_auc = val_auc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc": val_auc,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"  saved best checkpoint (val_auc={val_auc:.4f}) -> {ckpt_path}")

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"best_val_auc": best_auc, "history": history, "train_pos": n_pos, "train_neg": n_neg}, f, indent=2)
    print(f"Best val AUC: {best_auc:.4f}  (target > 0.70). Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
