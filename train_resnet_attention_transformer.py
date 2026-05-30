"""Train a stronger slice-attention Transformer for MRNet classification.

Architecture:
    MRI volume -> per-slice pretrained ResNet18 embeddings -> positional encoding
    -> Transformer Encoder over slice order -> learned attention pooling -> classifier.

This variant is designed to improve AUROC over a scratch CNN Transformer by using
stronger pretrained slice features and a pooling head that can learn which slices
are diagnostically important.

Example:
    python3 train_resnet_attention_transformer.py --task acl --plane sagittal --epochs 20 --data-root kneedata
"""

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
from torchvision.models import ResNet18_Weights, resnet18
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


class ResNet18SliceEncoder(nn.Module):
    """ImageNet-pretrained ResNet18 adapted from RGB to single-channel MRI slices."""

    def __init__(self, embed_dim: int = 512, pretrained: bool = True, dropout_p: float = 0.15) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        old_conv = net.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        net.conv1 = new_conv

        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(net.fc.in_features, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class AttentionPool(nn.Module):
    """Masked learned attention pooling over slice tokens."""

    def __init__(self, embed_dim: int, dropout_p: float = 0.25) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(tokens).squeeze(-1)
        scores = scores.masked_fill(mask < 0.5, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class ResNetAttentionTransformer(nn.Module):
    """
    Pretrained ResNet18 slice encoder + Transformer + attention pooling.

    Padded slices are ignored by both the Transformer key padding mask and the final
    attention pooling layer.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        transformer_layers: int = 2,
        transformer_heads: int = 8,
        dropout_p: float = 0.25,
        max_slices: int = 64,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % transformer_heads != 0:
            raise ValueError("--embed-dim must be divisible by --transformer-heads")

        self.encoder = ResNet18SliceEncoder(
            embed_dim=embed_dim,
            pretrained=pretrained,
            dropout_p=dropout_p,
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_slices, embed_dim))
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
        self.pool = AttentionPool(embed_dim=embed_dim, dropout_p=dropout_p)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout_p),
            nn.Linear(embed_dim, 1),
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.encoder.backbone.parameters():
            p.requires_grad = trainable
        self.encoder.backbone.eval()
        if trainable:
            self.encoder.backbone.train()

    def forward(self, volume: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, S, 1, H, W)
            mask: (B, S), 1 for real slices and 0 for padded slices
        Returns:
            exam logits shaped (B, 1)
        """
        b, s, ch, h, w = volume.shape
        if s > self.pos_embed.shape[1]:
            raise ValueError(f"Model supports at most {self.pos_embed.shape[1]} slices, got {s}.")

        x = volume.reshape(b * s, ch, h, w)
        embeddings = self.encoder(x).view(b, s, -1)
        tokens = embeddings + self.pos_embed[:, :s]

        key_padding_mask = mask < 0.5
        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        pooled, _ = self.pool(encoded, mask)
        return self.head(pooled)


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
    parser = argparse.ArgumentParser(description="ResNet18 attention Transformer for MRNet")
    parser.add_argument("--task", choices=("acl", "meniscus"), default="acl")
    parser.add_argument("--plane", choices=("axial", "coronal", "sagittal"), default="sagittal")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--max-slices", type=int, default=64)
    parser.add_argument("--spatial-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--no-pretrained", action="store_true")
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

    model = ResNetAttentionTransformer(
        embed_dim=args.embed_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout_p=args.dropout,
        max_slices=args.max_slices,
        pretrained=not args.no_pretrained,
    ).to(device)

    if args.freeze_backbone_epochs > 0:
        model.set_backbone_trainable(False)
        print(f"freezing ResNet backbone for first {args.freeze_backbone_epochs} epochs")

    backbone_params = list(model.encoder.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.backbone_lr},
        ],
        weight_decay=args.weight_decay,
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"resnet_attention_transformer_{args.task}_{args.plane}"
    ckpt_path = args.checkpoint_dir / f"{run_name}_best.pt"
    metrics_path = args.checkpoint_dir / f"{run_name}_metrics.json"
    best_valid_auc = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1:
            model.set_backbone_trainable(True)
            print("unfroze ResNet backbone")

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
