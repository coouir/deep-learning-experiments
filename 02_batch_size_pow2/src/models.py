"""A small fixed CNN used for the batch-size benchmark.

The architecture is deliberately frozen. Across the whole experiment the *only*
variable is the batch size, so the model must stay byte-for-byte identical
between runs — otherwise timing and accuracy differences could not be attributed
to the batch size alone.
"""

from __future__ import annotations

import torch.nn as nn


class SmallCNN(nn.Module):
    """A compact conv net: enough compute that per-step timing is meaningful,
    small enough that a full batch-size sweep finishes quickly."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(num_classes: int = 10) -> nn.Module:
    """Factory for the benchmark model."""
    return SmallCNN(num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (constant across the sweep)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
