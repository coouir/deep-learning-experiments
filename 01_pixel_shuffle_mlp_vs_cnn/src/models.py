"""Model definitions: a fully-connected MLP and a small CNN.

Both take a ``[N, 1, 28, 28]`` MNIST batch and output 10 class logits, so they
can be trained with the exact same loop for a clean comparison.
"""

from __future__ import annotations

import torch.nn as nn


class MLP(nn.Module):
    """Plain multi-layer perceptron.

    It flattens the image and treats every pixel as an independent feature, so
    it has no notion of spatial structure. A fixed pixel shuffle is therefore
    just a relabelling of its inputs and barely changes what it can learn.
    """

    def __init__(self, num_classes: int = 10, hidden: tuple[int, int] = (256, 128)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Small convolutional network.

    Convolutions assume that neighbouring pixels are related. When the pixels
    are shuffled, that assumption is broken and accuracy drops noticeably.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    """Factory: ``build_model("mlp")`` or ``build_model("cnn")``."""
    name = name.lower()
    if name == "mlp":
        return MLP(num_classes=num_classes)
    if name == "cnn":
        return CNN(num_classes=num_classes)
    raise ValueError(f"Unknown model '{name}'. Choose 'mlp' or 'cnn'.")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
