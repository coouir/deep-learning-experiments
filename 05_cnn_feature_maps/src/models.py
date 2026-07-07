"""A small 3-conv-layer CNN for CIFAR-10, able to expose its feature maps.

Three conv→BN→ReLU blocks (32 → 64 → 128 channels), each followed by 2×2 max
pooling, then a linear classifier. ``forward(x, return_features=True)`` returns
the activation map after each block's ReLU (before pooling), which is what we
visualise:

* block 1 → ``[32, 32, 32]``  (early: edges / colours)
* block 2 → ``[64, 16, 16]``  (mid: textures / parts)
* block 3 → ``[128, 8, 8]``   (late: object-ish, class-discriminative)
"""

from __future__ import annotations

import torch.nn as nn


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class SimpleCNN(nn.Module):
    """3 conv blocks + linear head. Feature maps are the post-ReLU activations."""

    def __init__(self, num_classes: int = 10, channels: tuple[int, int, int] = (32, 64, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.block1 = _block(3, c1)
        self.block2 = _block(c1, c2)
        self.block3 = _block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, num_classes),
        )

    def forward(self, x, return_features: bool = False):
        f1 = self.block1(x)          # [B, 32, 32, 32]
        f2 = self.block2(self.pool(f1))   # [B, 64, 16, 16]
        f3 = self.block3(self.pool(f2))   # [B, 128, 8, 8]
        logits = self.classifier(self.pool(f3))
        if return_features:
            return logits, [f1, f2, f3]
        return logits


def build_model(num_classes: int = 10) -> nn.Module:
    return SimpleCNN(num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
