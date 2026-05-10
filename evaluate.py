"""Validation/test metrics, ROC, and thresholds (filled in Phase 5)."""

from __future__ import annotations

import argparse

import torch

from config import DEFAULT_SEED, get_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MRNet checkpoints")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    print(f"Device: {device} (seed={args.seed})")


if __name__ == "__main__":
    main()
