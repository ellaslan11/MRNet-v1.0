"""Train a slice-attention Transformer for MRNet exam-level classification.

This is the proposal model: each 2D MRI slice is embedded by a CNN, the ordered
slice embeddings receive positional encodings, and a Transformer Encoder models
inter-slice context before producing one exam-level prediction.

Example:
    python3 train_slice_transformer.py --task acl --plane axial --epochs 20 --data-root kneedata
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEFAULT_SEED, ROOT_DIR, SPLITS_JSON, get_device, set_seed
from dataset import MRNetVolumeDataset


def collate_exams(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "volume": torch.stack([b["volume"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "exam_id": [b["exam_id"] for b in batch],
    }


class SliceCNNEncoder(nn.Module):
    """Small CNN that maps one MRI slice to a fixed-length embedding."""

    def __init__(self, embed_dim: int = 256, dropout_p: float = 0.15) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class SliceAttentionTransformer(nn.Module):
    """
    CNN slice embeddings + Transformer Encoder over the slice sequence.

    The model uses a learned CLS token for exam-level classification. Padded slices
    are ignored with ``src_key_padding_mask``.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout_p: float = 0.25,
        max_slices: int = 64,
    ) -> None:
        super().__init__()
        if embed_dim % transformer_heads != 0:
            raise ValueError("--embed-dim must be divisible by --transformer-heads")

        self.encoder = SliceCNNEncoder(embed_dim=embed_dim, dropout_p=dropout_p)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_slices + 1, embed_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=transformer_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout_p,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout_p),
            nn.Linear(embed_dim, 1),
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, volume: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, S, 1, H, W)
            mask: (B, S), 1 for real slices and 0 for padded slices
        Returns:
            exam logits shaped (B, 1)
        """
        b, s, ch, h, w = volume.shape
        if s + 1 > self.pos_embed.shape[1]:
            raise ValueError(
                f"Model was built for at most {self.pos_embed.shape[1] - 1} slices, got {s}."
            )

        x = volume.reshape(b * s, ch, h, w)
        slice_embeddings = self.encoder(x).view(b, s, -1)

        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, slice_embeddings], dim=1)
        tokens = tokens + self.pos_embed[:, : s + 1]

        # True means "ignore this token" for PyTorch Transformer masks.
        cls_keep = torch.zeros((b, 1), dtype=torch.bool, device=mask.device)
        padded_slices = mask < 0.5
        key_padding_mask = torch.cat([cls_keep, padded_slices], dim=1)

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        return self.head(encoded[:, 0])


def auc_binary(labels: list[float], scores: list[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float32)))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.train()
    losses: list[float] = []
    correct = 0
    total = 0

    for batch in tqdm(loader, desc="train", leave=False):
        volume = batch["volume"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(volume, mask)
        loss = criterion(logits, labels.unsqueeze(1))
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        preds = (torch.sigmoid(logits).squeeze(1) >= 0.5).float()
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())

    return float(np.mean(losses)), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float, float]:
    model.eval()
    losses: list[float] = []
    correct = 0
    total = 0
    all_labels: list[float] = []
    all_scores: list[float] = []

    for batch in tqdm(loader, desc="valid", leave=False):
        volume = batch["volume"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        logits = model(volume, mask)
        loss = criterion(logits, labels.unsqueeze(1))
        losses.append(float(loss.item()))

        probs = torch.sigmoid(logits).squeeze(1)
        preds = (probs >= 0.5).float()
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_scores.extend(probs.cpu().numpy().tolist())

    return float(np.mean(losses)), correct / max(total, 1), auc_binary(all_labels, all_scores)


def count_positives(dataset: MRNetVolumeDataset) -> tuple[int, int]:
    key = dataset.label_key
    n_pos = sum(int(r[key]) for r in dataset._records)
    n_neg = len(dataset._records) - n_pos
    return n_pos, n_neg


def check_data_root(data_root: Path, plane: str) -> None:
    missing = [
        data_root / "train" / plane,
        data_root / "valid" / plane,
    ]
    missing = [p for p in missing if not p.is_dir()]
    if missing:
        joined = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Could not find MRNet slice folders. Expected directories:\n"
            f"  {joined}\n"
            "Pass --data-root /path/to/MRNet-v1.0/kneedata if the data is elsewhere."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Slice-attention Transformer for MRNet")
    parser.add_argument("--task", choices=("acl", "meniscus"), default="acl")
    parser.add_argument("--plane", choices=("axial", "coronal", "sagittal"), default="axial")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--max-slices", type=int, default=64)
    parser.add_argument("--spatial-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--splits", type=Path, default=SPLITS_JSON)
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "kneedata")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT_DIR / "checkpoints")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_root = args.data_root.expanduser().resolve()
    check_data_root(data_root, args.plane)

    device = get_device(prefer_cuda=not args.cpu)
    print(f"device={device} data_root={data_root} task={args.task} plane={args.plane}")

    spatial_size = (args.spatial_size, args.spatial_size)
    train_ds = MRNetVolumeDataset(
        "train",
        plane=args.plane,
        task=args.task,
        splits_path=args.splits,
        root=data_root,
        spatial_size=spatial_size,
        max_slices=args.max_slices,
    )
    valid_ds = MRNetVolumeDataset(
        "val",
        plane=args.plane,
        task=args.task,
        splits_path=args.splits,
        root=data_root,
        spatial_size=spatial_size,
        max_slices=args.max_slices,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_exams,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_exams,
    )

    n_pos, n_neg = count_positives(train_ds)
    pos_weight = torch.tensor([max(n_neg, 1) / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = SliceAttentionTransformer(
        embed_dim=args.embed_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout_p=args.dropout,
        max_slices=args.max_slices,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"slice_transformer_{args.task}_{args.plane}"
    ckpt_path = args.checkpoint_dir / f"{run_name}_best.pt"
    metrics_path = args.checkpoint_dir / f"{run_name}_metrics.json"
    best_valid_auc = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, device, optimizer, criterion)
        valid_loss, valid_acc, valid_auc = evaluate(model, valid_loader, device, criterion)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "valid_loss": valid_loss,
                "valid_acc": valid_acc,
                "valid_auc": valid_auc,
            }
        )

        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}% "
            f"valid_loss={valid_loss:.4f} valid_acc={valid_acc * 100:.2f}% "
            f"valid_auc={valid_auc:.4f}"
        )

        if not args.no_save and valid_auc == valid_auc and valid_auc > best_valid_auc:
            best_valid_auc = valid_auc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "valid_loss": valid_loss,
                    "valid_acc": valid_acc,
                    "valid_auc": valid_auc,
                    "args": vars(args),
                },
                ckpt_path,
            )

    if not args.no_save:
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_valid_auc": best_valid_auc,
                    "train_pos": n_pos,
                    "train_neg": n_neg,
                    "history": history,
                },
                f,
                indent=2,
            )
        print(f"saved_checkpoint={ckpt_path}")
        print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()
