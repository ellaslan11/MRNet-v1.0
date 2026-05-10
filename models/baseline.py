"""AlexNet per-slice encoder with global max-pooling over slices (MRNet baseline)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import AlexNet_Weights, alexnet


class MRNetBaselineAlexNet(nn.Module):
    """
    Torchvision AlexNet ``features`` + ``avgpool`` on each slice (single-channel MRI: first conv is
    ``Conv2d(1, 64, ...)``). Slice embeddings are max-pooled over the slice dimension (padded
    slices are masked out with ``-inf`` before ``max``). A linear head outputs one logit per exam.
    """

    def __init__(
        self,
        *,
        dropout_p: float = 0.5,
        weights: AlexNet_Weights | None = None,
    ) -> None:
        super().__init__()
        net = alexnet(weights=weights)
        old_conv = net.features[0]
        pretrained_w = old_conv.weight.data.clone() if weights is not None else None
        pretrained_b = old_conv.bias.data.clone() if weights is not None else None
        net.features[0] = nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2)
        if pretrained_w is not None:
            with torch.no_grad():
                net.features[0].weight.copy_(pretrained_w.mean(dim=1, keepdim=True))
                net.features[0].bias.copy_(pretrained_b)
        self.features = net.features
        self.avgpool = net.avgpool
        embed_dim = 256 * 6 * 6
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, volume: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, S, 1, H, W)
            mask: (B, S) with 1.0 for real slices, 0.0 for padding
        Returns:
            logits (B, 1)
        """
        b, s, c, h, w = volume.shape
        x = volume.reshape(b * s, c, h, w)
        z = self.avgpool(self.features(x))
        z = z.flatten(1)
        z = z.view(b, s, -1)
        m = mask.unsqueeze(-1)
        z = z.masked_fill(m < 0.5, float("-inf"))
        pooled, _ = z.max(dim=1)
        pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        logits = self.head(self.dropout(pooled))
        return logits
