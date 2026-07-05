"""Plain and residual CIFAR networks, parameterised by depth.

Architecture follows He et al. (2015) for CIFAR: a 3x3 conv stem (16 filters),
then three stages of ``n`` blocks with 16 / 32 / 64 filters on 32x32 / 16x16 /
8x8 feature maps, global average pooling, and a linear classifier. The depth is
``6n + 2`` (so n=3 → 20 layers, n=9 → 56 layers).

Each block is two 3x3 conv+BN+ReLU. **The ONLY difference between the two
families is the skip connection**: the residual family adds the block's input to
its output (``out = relu(F(x) + x)``); the plain family does not
(``out = relu(F(x))``). Both share BatchNorm and ReLU — so vanishing gradients
are handled in *both*, and any gap between them isolates the effect of the
residual connection itself.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    """Two 3x3 conv+BN+ReLU, with an optional identity/projection skip."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Projection shortcut only when the shape changes (stride or channels).
        self.shortcut: nn.Module = nn.Identity()
        if residual and (stride != 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class CifarNet(nn.Module):
    """He-et-al. CIFAR network of depth ``6n+2``; ``residual`` toggles skips."""

    def __init__(self, depth: int, residual: bool = True, num_classes: int = 10):
        super().__init__()
        if (depth - 2) % 6 != 0:
            raise ValueError(f"depth must be 6n+2 (e.g. 20, 32, 44, 56); got {depth}")
        n = (depth - 2) // 6
        self.depth = depth
        self.residual = residual

        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_stage(16, 16, n, stride=1, residual=residual)
        self.layer2 = self._make_stage(16, 32, n, stride=2, residual=residual)
        self.layer3 = self._make_stage(32, 64, n, stride=2, residual=residual)
        self.fc = nn.Linear(64, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch, out_ch, n, stride, residual) -> nn.Sequential:
        blocks = [BasicBlock(in_ch, out_ch, stride, residual)]
        for _ in range(n - 1):
            blocks.append(BasicBlock(out_ch, out_ch, 1, residual))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def build_model(depth: int, residual: bool = True, num_classes: int = 10) -> nn.Module:
    """Factory: ``build_model(56, residual=False)`` → a 56-layer plain net."""
    return CifarNet(depth, residual=residual, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
