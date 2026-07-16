"""Pre-activation CIFAR networks: the *same* backbone with two block types.

Architecture follows He et al. (2015) for CIFAR — a 3x3 conv stem (16 filters),
three stages of ``n`` blocks with 16 / 32 / 64 filters on 32x32 / 16x16 / 8x8
feature maps, global average pooling, a linear classifier — but with the
**pre-activation** block ordering of He et al. (2016), i.e. ``BN -> ReLU ->
conv -> BN -> ReLU -> conv``. Depth is ``6n + 2`` (n=3 -> 20, n=9 -> 56,
n=18 -> 110).

Two block types, three experiment arms
--------------------------------------
``PlainBlock``     ``y = G(x)``       — no additive path.
``ResidualBlock``  ``y = x + F(x)``   — standard skip connection.

The three arms are ``(block, init)`` pairs:

===========  ==============  ==========  ==========================
arm          block class     init        function at initialisation
===========  ==============  ==========  ==========================
plain        PlainBlock      kaiming     not identity
identity     PlainBlock      dirac       exact identity
resnet       ResidualBlock   kaiming     exact identity (F zero-init)
===========  ==============  ==========  ==========================

``plain`` and ``identity`` share **one class, one forward, one shape** — they
differ *only* in the argument handed to :func:`src.init.initialize`. That
invariant is checked at runtime by :func:`assert_same_architecture`.

Why pre-activation
------------------
It puts ReLU on the *input* side of the block, so ``ResidualBlock`` computes
``x + F(x)`` exactly rather than ``relu(F(x) + x)``. Consequently the single
quantity ``||block(x) - x|| / ||x||`` means "departure from identity" for
``identity`` and "size of the residual branch ||F(x)||/||x||" for ``resnet`` —
the two arms become directly comparable on one axis. See ``drift.py``.

Why ReLU does not break the identity initialisation
---------------------------------------------------
ReLU is idempotent. Once the signal is non-negative (the stem ends in a ReLU),
a Dirac-initialised conv passes it through unchanged and the following ReLU is
a no-op. A stack of Dirac convs is therefore an *exact* identity map on that
signal — no CReLU or channel-mirroring trick needed. BatchNorm, on the other
hand, does break it (``BN(x) != x`` under batch statistics), which is why
``norm="none"`` is the default for the headline runs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Stage layout: (out_channels, stride of the stage's first block).
STAGES: tuple[tuple[int, int], ...] = ((16, 1), (32, 2), (64, 2))
STEM_CHANNELS = 16


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


def make_norm(norm: str, channels: int) -> nn.Module:
    """``"bn"`` -> BatchNorm2d, ``"none"`` -> Identity (a structural no-op)."""
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"norm must be 'bn' or 'none'; got {norm!r}")


class PlainBlock(nn.Module):
    """``y = G(x)`` where ``G = conv2 . relu . norm2 . conv1 . relu . norm1``.

    Used by BOTH the ``plain`` and ``identity`` arms. Nothing here knows about
    initialisation — that is the whole point.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm: str = "none"):
        super().__init__()
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride
        # Identity is undefined where the shape changes; drift stats skip these.
        self.is_transition = stride != 1 or in_ch != out_ch

        self.norm1 = make_norm(norm, in_ch)
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.norm2 = make_norm(norm, out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.relu(self.norm1(x)))
        return self.conv2(F.relu(self.norm2(h)))


class ResidualBlock(nn.Module):
    """``y = x + F(x)``, with a 1x1 projection shortcut where the shape changes.

    The projection sees the *pre-activated* input (ResNet-v2 convention), so the
    additive path stays clean.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm: str = "none"):
        super().__init__()
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride
        self.is_transition = stride != 1 or in_ch != out_ch

        self.norm1 = make_norm(norm, in_ch)
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.norm2 = make_norm(norm, out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)

        self.shortcut: nn.Module | None = None
        if self.is_transition:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.norm1(x))
        residual = self.conv2(F.relu(self.norm2(self.conv1(pre))))
        skip = x if self.shortcut is None else self.shortcut(pre)
        return skip + residual


BLOCKS: dict[str, type[nn.Module]] = {"plain": PlainBlock, "residual": ResidualBlock}


class CifarNet(nn.Module):
    """Depth-``6n+2`` pre-activation CIFAR net; ``block`` selects the block type.

    The stem and the classifier are shared, un-swapped, and identically
    initialised across all arms. Only the blocks differ.
    """

    def __init__(self, depth: int, block: str = "plain", norm: str = "none", num_classes: int = 10):
        super().__init__()
        if (depth - 2) % 6 != 0:
            raise ValueError(f"depth must be 6n+2 (e.g. 20, 56, 110); got {depth}")
        if block not in BLOCKS:
            raise ValueError(f"block must be one of {sorted(BLOCKS)}; got {block!r}")
        n = (depth - 2) // 6
        self.depth, self.block_type, self.norm_type = depth, block, norm

        block_cls = BLOCKS[block]
        self.stem = conv3x3(3, STEM_CHANNELS)

        # A flat ModuleList (not nested Sequentials) so drift logging can walk
        # the blocks in order and probe each one's input/output.
        blocks: list[nn.Module] = []
        in_ch = STEM_CHANNELS
        for out_ch, stride in STAGES:
            for b in range(n):
                blocks.append(block_cls(in_ch, out_ch, stride if b == 0 else 1, norm))
                in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

        self.norm_out = make_norm(norm, in_ch)
        self.fc = nn.Linear(in_ch, num_classes)

    def stem_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stem + ReLU. The ReLU matters: it puts the signal in the non-negative
        cone, which is exactly where a Dirac-initialised block is the identity."""
        return F.relu(self.stem(x))

    def head_forward(self, h: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm_out(h))
        return self.fc(F.adaptive_avg_pool2d(h, 1).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem_forward(x)
        for block in self.blocks:
            h = block(h)
        return self.head_forward(h)

    def block_names(self) -> list[str]:
        """``["stage1.block0", ...]`` — stage index derived from the block order."""
        n = (self.depth - 2) // 6
        return [f"stage{i // n + 1}.block{i % n}" for i in range(len(self.blocks))]


def build_model(depth: int, block: str = "plain", norm: str = "none", num_classes: int = 10) -> CifarNet:
    """Factory: ``build_model(110, block="residual")`` -> a 110-layer ResNet."""
    return CifarNet(depth, block=block, norm=norm, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_same_architecture(a: nn.Module, b: nn.Module) -> None:
    """Guard the experiment's central claim: ``plain`` and ``identity`` differ in
    initialisation *only*. Raises if their parameter shapes ever diverge."""
    sa = {k: tuple(v.shape) for k, v in a.state_dict().items()}
    sb = {k: tuple(v.shape) for k, v in b.state_dict().items()}
    if sa != sb:
        only_a = sorted(set(sa) - set(sb))
        only_b = sorted(set(sb) - set(sa))
        mismatched = sorted(k for k in set(sa) & set(sb) if sa[k] != sb[k])
        raise AssertionError(
            "plain and identity must share one architecture, but state_dicts differ:\n"
            f"  only in first:  {only_a}\n"
            f"  only in second: {only_b}\n"
            f"  shape mismatch: {mismatched}"
        )
