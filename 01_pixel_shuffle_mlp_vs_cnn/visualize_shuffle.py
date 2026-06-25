"""Visualise the fixed pixel shuffle on a few MNIST digits.

Top row    : original MNIST images.
Bottom row : the SAME fixed permutation applied to each of them.

Run:
    python visualize_shuffle.py
Produces ``assets/shuffle_example.png``.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from src.data import make_permutation


def main(num_digits: int = 8, data_dir: str = "data", out_path: str = "assets/shuffle_example.png") -> None:
    dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transforms.ToTensor())
    perm = make_permutation(seed=42)  # same permutation the experiments use

    # Pick the first occurrence of digits 0..num_digits-1 so the row is varied.
    picks: dict[int, int] = {}
    for idx in range(len(dataset)):
        label = int(dataset[idx][1])
        if label < num_digits and label not in picks:
            picks[label] = idx
        if len(picks) == num_digits:
            break
    indices = [picks[d] for d in sorted(picks)]

    fig, axes = plt.subplots(2, num_digits, figsize=(1.5 * num_digits, 3.6))
    for col, idx in enumerate(indices):
        img, label = dataset[idx]
        original = img.squeeze(0)
        shuffled = img.reshape(1, -1)[:, perm].reshape(28, 28)

        axes[0, col].imshow(original, cmap="gray")
        axes[0, col].set_title(str(int(label)), fontsize=11)
        axes[1, col].imshow(shuffled, cmap="gray")
        for row in (0, 1):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    axes[0, 0].set_ylabel("original", fontsize=12)
    axes[1, 0].set_ylabel("shuffled", fontsize=12)
    fig.suptitle(
        "Fixed pixel shuffle on MNIST — the same permutation is applied to every image",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
