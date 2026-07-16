"""Measuring how far a network has drifted from the identity map.

Three quantities, logged every epoch (including epoch 0, at initialisation).

Weight-space, per convolution
-----------------------------
``w_drift``    ``||W - delta||_F / ||delta||_F`` — the requested ``||W - I||``,
               divided by ``||delta||_F = sqrt(min(in, out))`` so convs of
               different width are comparable. Zero at Dirac init.
``cos_dirac``  cosine similarity between ``W`` and ``delta``. Scale-invariant,
               so it survives the BatchNorm confound described below.
``w_norm``     ``||W||_F``, logged so the two above can be disentangled.

Function-space, per block
-------------------------
``fn_drift``   ``||block(h) - h|| / ||h||`` on a fixed probe batch.

``fn_drift`` is the headline metric, because it means the *same thing* on both
arms of interest: for ``identity`` it is the departure from the identity map,
and for ``resnet``, since a pre-activation block computes ``y = x + F(x)``
exactly, it is ``||F(h)|| / ||h||`` — the size of the residual branch. One
formula, one axis, two mechanisms.

Two caveats worth knowing before reading the plots
--------------------------------------------------
1. **BatchNorm makes the weight metrics lie.** BN is invariant to the scale of
   the preceding conv, so weight decay shrinks ``||W||`` — and inflates
   ``w_drift`` — while the function computed does not change at all. Under
   ``--norm bn``, trust ``cos_dirac`` and ``fn_drift``, not ``w_drift``.
2. **``fn_drift`` is measured in eval mode**, i.e. on the function the network
   would actually deploy. With ``--norm bn`` at epoch 0 the running statistics
   are still ``(0, 1)``, so BN is a no-op and ``fn_drift`` reads ~0 for reasons
   that have nothing to do with the initialisation. It becomes meaningful only
   once BN has seen data. Under ``--norm none`` (the default) there is no such
   degeneracy: the epoch-0 reading is an exact statement about the init.

Transition blocks (16->32 and 32->64, both stride 2) cannot be the identity for
*any* arm — a ResNet needs a projection shortcut there too. They are tagged
``is_transition`` and excluded from the aggregate statistics.
"""

from __future__ import annotations

import csv
import math
import os

import torch

from .init import dirac_reference
from .models import CifarNet

PROBE_SIZE = 256

WEIGHT_FIELDS = [
    "arm", "depth", "norm", "seed", "epoch", "layer_idx", "layer_name",
    "stage", "is_transition", "in_ch", "out_ch", "w_drift", "cos_dirac", "w_norm",
]
FUNCTION_FIELDS = [
    "arm", "depth", "norm", "seed", "epoch", "block_idx", "block_name",
    "stage", "is_transition", "fn_drift",
]


def probe_batch(train_x: torch.Tensor, size: int = PROBE_SIZE) -> torch.Tensor:
    """A fixed, un-augmented slice of training images — the same one every epoch."""
    return train_x[:size]


def _conv_changes_shape(conv: torch.nn.Conv2d) -> bool:
    """Whether *this* conv can be an identity at all.

    Judged per convolution, not per block: in a transition block only ``conv1``
    changes shape (16->32, stride 2). Its ``conv2`` is C->C, stride 1, so the
    Dirac filter is perfectly well defined there and its drift counts.
    """
    return conv.in_channels != conv.out_channels or conv.stride != (1, 1)


@torch.no_grad()
def weight_drift_rows(model: CifarNet, meta: dict, epoch: int) -> list[dict]:
    """One row per block convolution: distance from the Dirac filter."""
    rows: list[dict] = []
    layer_idx = 0
    for block, block_name in zip(model.blocks, model.block_names()):
        stage = int(block_name[len("stage")])
        for k, conv in enumerate((block.conv1, block.conv2), start=1):
            w = conv.weight.detach()
            delta = dirac_reference(w)
            delta_norm = math.sqrt(min(conv.in_channels, conv.out_channels))
            w_norm = w.norm().item()
            cos = torch.sum(w * delta).item() / (w_norm * delta_norm) if w_norm > 0 else 0.0
            rows.append({
                **meta,
                "epoch": epoch,
                "layer_idx": layer_idx,
                "layer_name": f"{block_name}.conv{k}",
                "stage": stage,
                "is_transition": int(_conv_changes_shape(conv)),
                "in_ch": conv.in_channels,
                "out_ch": conv.out_channels,
                "w_drift": (w - delta).norm().item() / delta_norm,
                "cos_dirac": cos,
                "w_norm": w_norm,
            })
            layer_idx += 1
    return rows


@torch.no_grad()
def function_drift_rows(model: CifarNet, probe: torch.Tensor, meta: dict, epoch: int) -> list[dict]:
    """One row per block: ``||block(h) - h|| / ||h||`` on the fixed probe batch.

    Shape-changing blocks get ``fn_drift = nan`` — the comparison is undefined.
    """
    was_training = model.training
    model.eval()

    rows: list[dict] = []
    h = model.stem_forward(probe)
    for idx, (block, block_name) in enumerate(zip(model.blocks, model.block_names())):
        h_in = h
        h = block(h_in)
        if block.is_transition:
            fn_drift = float("nan")
        else:
            fn_drift = ((h - h_in).norm() / h_in.norm()).item()
        rows.append({
            **meta,
            "epoch": epoch,
            "block_idx": idx,
            "block_name": block_name,
            "stage": int(block_name[len("stage")]),
            "is_transition": int(block.is_transition),
            "fn_drift": fn_drift,
        })

    model.train(was_training)
    return rows


def mean_fn_drift(rows: list[dict]) -> float:
    """Average ``fn_drift`` over the shape-preserving blocks of one epoch."""
    vals = [r["fn_drift"] for r in rows if not r["is_transition"] and not math.isnan(r["fn_drift"])]
    return sum(vals) / len(vals) if vals else float("nan")


def _write_csv(rows: list[dict], fields: list[str], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_drift_csvs(weight_rows: list[dict], function_rows: list[dict], out_dir: str) -> None:
    _write_csv(weight_rows, WEIGHT_FIELDS, os.path.join(out_dir, "drift_weights.csv"))
    _write_csv(function_rows, FUNCTION_FIELDS, os.path.join(out_dir, "drift_function.csv"))
