"""Train a TransUNet-style classifier on MRNet exam labels.

The MRNet labels are exam-level labels, not pixel segmentation masks. This script
therefore adapts TransUNet for classification: each MRI slice is encoded with a
UNet-like CNN, compact bottleneck tokens are processed by a Transformer encoder,
and slice logits are max-pooled into one exam-level prediction.

Example:
    python3 train_transunet.py --task acl --plane axial --epochs 20 --data-root kneedata
"""

from __future__ import annotations

import argparse
import json
import math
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


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransUNetSliceClassifier(nn.Module):
    """
    Compact TransUNet-style slice model with MRNet-style exam aggregation.

    For each 2D slice:
    - CNN encoder creates local features.
    - Bottleneck features are pooled to a small token grid.
    - Transformer encoder models long-range spatial relationships.
    - Lightweight decoder fuses Transformer features with CNN skip features.
    - A slice-level classifier emits one logit.

    For each exam, padded slices are masked and real slice logits are max pooled.
    """

    def __init__(
        self,
        base_channels: int = 12,
        transformer_dim: int = 192,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        token_grid: int = 8,
        dropout_p: float = 0.25,
    ) -> None:
        super().__init__()
        if transformer_dim % transformer_heads != 0:
            raise ValueError("--transformer-dim must be divisible by --transformer-heads")

        c = base_channels
        self.token_grid = token_grid
        self.enc1 = ConvBlock(1, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)

        self.to_tokens = nn.Conv2d(c * 8, transformer_dim, kernel_size=1)
        self.from_tokens = nn.Conv2d(transformer_dim, c * 8, kernel_size=1)
        self.pos_embed = nn.Parameter(torch.zeros(1, token_grid * token_grid, transformer_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_dim * 4,
            dropout=dropout_p,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)

        self.dropout = nn.Dropout(dropout_p)
        self.slice_head = nn.Linear(c * 2, 1)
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
        x = volume.reshape(b * s, ch, h, w)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        token_map = F.adaptive_avg_pool2d(e4, (self.token_grid, self.token_grid))
        token_map = self.to_tokens(token_map)
        tokens = token_map.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens)

        side = int(math.sqrt(tokens.shape[1]))
        z = tokens.transpose(1, 2).reshape(b * s, -1, side, side)
        z = self.from_tokens(z)
        z = F.interpolate(z, size=e4.shape[-2:], mode="bilinear", align_corners=False)

        d3 = self.up3(z)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        pooled = F.adaptive_avg_pool2d(d2, output_size=1).flatten(1)
        slice_logits = self.slice_head(self.dropout(pooled)).view(b, s)

        slice_logits = slice_logits.masked_fill(mask < 0.5, float("-inf"))
        exam_logits = slice_logits.max(dim=1).values
        exam_logits = torch.nan_to_num(exam_logits, nan=0.0, posinf=0.0, neginf=0.0)
        return exam_logits.unsqueeze(1)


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
    parser = argparse.ArgumentParser(description="TransUNet-style MRNet classifier")
    parser.add_argument("--task", choices=("acl", "meniscus"), default="acl")
    parser.add_argument("--plane", choices=("axial", "coronal", "sagittal"), default="axial")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=12)
    parser.add_argument("--transformer-dim", type=int, default=192)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--token-grid", type=int, default=8)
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
    model = TransUNetSliceClassifier(
        base_channels=args.base_channels,
        transformer_dim=args.transformer_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        token_grid=args.token_grid,
        dropout_p=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint_dir / f"transunet_{args.task}_{args.plane}_best.pt"
    metrics_path = args.checkpoint_dir / f"transunet_{args.task}_{args.plane}_metrics.json"
    best_valid_loss = float("inf")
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

        if not args.no_save and valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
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
                    "best_valid_loss": best_valid_loss,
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
