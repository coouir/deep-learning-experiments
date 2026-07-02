"""A fully-connected autoencoder whose dropout rate is configurable.

The same architecture is used for every run; only the dropout probability
changes. Dropout layers sit after each hidden ReLU in both the encoder and the
decoder — not on the latent code or the final reconstruction. With
``dropout=0.0`` they are no-ops, which gives the (overfitting-prone) baseline.

The network is intentionally roomy relative to the tiny training subset, so the
baseline can memorise the training images and overfitting is easy to see.
"""

from __future__ import annotations

import torch.nn as nn

IMG_DIM = 28 * 28


class Autoencoder(nn.Module):
    """Symmetric MLP autoencoder: 784 → 512 → 256 → latent → 256 → 512 → 784."""

    def __init__(
        self,
        latent_dim: int = 64,
        hidden: tuple[int, int] = (512, 256),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dropout = dropout
        h1, h2 = hidden

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMG_DIM, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h2, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h2, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h1, IMG_DIM),
            nn.Sigmoid(),  # pixels in [0, 1]
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon.view(-1, 1, 28, 28)


def build_model(latent_dim: int = 64, dropout: float = 0.0) -> nn.Module:
    """Factory: ``build_model(dropout=0.5)``."""
    return Autoencoder(latent_dim=latent_dim, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (constant across dropout rates)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
