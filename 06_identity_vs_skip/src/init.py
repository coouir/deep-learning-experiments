"""Initialisation schemes — the *only* thing separating ``plain`` from ``identity``.

Two schemes apply to the convolutions inside the blocks:

``"kaiming"``  He normal (fan_out, relu). The textbook choice.
``"dirac"``    Dirac delta, i.e. ``W[i, i, centre, centre] = 1``. Each conv then
               computes the identity, so the whole block does too.

Scope
-----
The scheme applies to **block convolutions only**. The stem (3 -> 16) and the
classifier are shared machinery, not part of the residual-vs-identity question,
and they are initialised identically (same seed, same values) for every arm.
Diracing the stem would leave 13 of 16 channels at exactly zero and make the
stage-1 signal rank-3 — a handicap unrelated to what we are measuring.

Where Dirac is not the identity
-------------------------------
``nn.init.dirac_`` fills ``W[i, i, centre, centre] = 1`` for ``i < min(in, out)``
and zeroes the rest. So at the two stage transitions (16->32 stride 2, 32->64
stride 2):

* extra output channels start at zero  — "identity (+) zeros", an embedding that
  preserves the signal rather than destroying it;
* ``stride=2`` turns the conv into ``x[:, :, ::2, ::2]`` — decimation, not identity.

This is **not** a defect peculiar to the identity arm: a ResNet cannot add ``x``
across a shape change either, which is why it needs a projection shortcut there.
All three arms give up the identity at the same two places, symmetrically. Those
blocks carry ``is_transition=True`` and are excluded from drift statistics.

Residual zero-init
------------------
``residual_zero_init`` zeroes the last conv of every residual block, so
``F(x) = 0`` and ``y = x`` at step 0. Two things follow: without BatchNorm it
keeps deep ResNets from blowing up (the SkipInit / Fixup trick), and it puts the
``resnet`` and ``identity`` arms at *exactly the same starting function*. The
experiment then asks one clean question — who stays there?
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .models import CifarNet, PlainBlock, ResidualBlock

SCHEMES = ("kaiming", "dirac")


def _kaiming_conv(conv: nn.Conv2d) -> None:
    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")


def _dirac_conv(conv: nn.Conv2d) -> None:
    """Identity filter. For ``out_ch > in_ch`` the surplus channels stay zero;
    for ``stride > 1`` the result decimates rather than copies. See module docs."""
    nn.init.dirac_(conv.weight)


def initialize(
    model: CifarNet,
    scheme: str = "kaiming",
    seed: int = 42,
    residual_zero_init: bool = True,
) -> CifarNet:
    """Initialise ``model`` in place and return it.

    ``scheme`` governs the block convolutions. The stem, the classifier and all
    norm layers are set identically for every arm, from ``seed``, before any
    scheme-dependent work — so the arms cannot drift apart through the RNG.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}; got {scheme!r}")

    # --- shared parts, seeded identically across arms -------------------------
    torch.manual_seed(seed)
    _kaiming_conv(model.stem)
    nn.init.kaiming_normal_(model.fc.weight, mode="fan_out", nonlinearity="relu")
    nn.init.zeros_(model.fc.bias)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # --- block convolutions: the one place the arms diverge -------------------
    for block in model.blocks:
        if isinstance(block, PlainBlock):
            convs = [block.conv1, block.conv2]
        elif isinstance(block, ResidualBlock):
            convs = [block.conv1, block.conv2]
            if block.shortcut is not None:
                _kaiming_conv(block.shortcut)  # projection is never an identity
        else:
            raise TypeError(f"unknown block type {type(block).__name__}")

        for conv in convs:
            _dirac_conv(conv) if scheme == "dirac" else _kaiming_conv(conv)

        # F(x) = 0 at init, so y = x. Applied after the scheme, deliberately.
        if isinstance(block, ResidualBlock) and residual_zero_init:
            nn.init.zeros_(block.conv2.weight)

    return model


def dirac_reference(weight: torch.Tensor) -> torch.Tensor:
    """The Dirac tensor ``delta`` that ``weight`` is compared against in drift stats."""
    delta = torch.zeros_like(weight)
    nn.init.dirac_(delta)
    return delta
