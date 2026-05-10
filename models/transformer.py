"""Slice-sequence transformer on top of shared CNN embeddings (Phase 4)."""

from __future__ import annotations

import torch.nn as nn


class SliceTransformerMRNet(nn.Module):
    """Placeholder module; encoder and pooling completed in Phase 4."""

    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        raise NotImplementedError("Implement SliceTransformerMRNet in Phase 4.")
