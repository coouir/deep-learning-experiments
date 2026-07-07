"""Feature-map visualisation.

Two views, for a chosen input image:

* :func:`feature_grid` — **all** channels of one conv layer as a grid, so you can
  see what each of the layer's filters responded to.
* :func:`activation_response` — the **sum over all channels** of the *last* conv
  layer, upsampled and overlaid on the image. Because those activations are
  post-ReLU (non-negative), their sum highlights the regions the network reacted
  to most strongly — a cheap "where did the CNN look?" map.
"""

from __future__ import annotations

from math import ceil

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .data import denormalize


def feature_grid(fmap: torch.Tensor, path: str, title: str, ncols: int = 16) -> None:
    """Grid of every channel of ``fmap`` ([C, H, W]); each channel min-max scaled."""
    fmap = fmap.detach().cpu()
    c = fmap.shape[0]
    ncols = min(ncols, c)
    nrows = ceil(c / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 0.7, nrows * 0.7))
    axes = np.array(axes).reshape(nrows, ncols)
    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        ax.axis("off")
        if i < c:
            ch = fmap[i]
            ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
            ax.imshow(ch, cmap="viridis")
    fig.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def activation_response(image: torch.Tensor, fmap_last: torch.Tensor, path: str, title: str) -> None:
    """Sum the last conv layer's channels into one heatmap and overlay it.

    ``image`` is a normalised ``[3, 32, 32]`` tensor; ``fmap_last`` is ``[C, H, W]``.
    """
    img = denormalize(image).permute(1, 2, 0).numpy()          # [32, 32, 3] in [0, 1]
    heat = fmap_last.detach().cpu().sum(0)                      # [H, W], >= 0 (post-ReLU)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    heat_up = F.interpolate(
        heat[None, None], size=img.shape[:2], mode="bilinear", align_corners=False
    )[0, 0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    axes[0].imshow(img)
    axes[0].set_title("input")
    axes[1].imshow(heat_up, cmap="jet")
    axes[1].set_title("Σ last-layer feature maps")
    axes[2].imshow(img)
    axes[2].imshow(heat_up, cmap="jet", alpha=0.5)
    axes[2].set_title("overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
