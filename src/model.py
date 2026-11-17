"""Convolutional autoencoder.  Owner: student B.

Same architecture as section 4 of the Week 3 lecture (for 64x64 input):

    input        1 x 64 x 64
    encoder 1    8 x 32 x 32   conv 3x3 stride 2 + ReLU
    encoder 2   16 x 16 x 16   conv 3x3 stride 2 + ReLU
    bottleneck   C x  8 x  8   conv 3x3 stride 2          (C = latent_channels, default 4)
    decoder 1   16 x 16 x 16   upsample x2, conv + ReLU
    decoder 2    8 x 32 x 32   upsample x2, conv + ReLU
    output       1 x 64 x 64   upsample x2, conv + sigmoid (images are in [0, 1])

`latent_channels` controls the bottleneck size -> used for comparison 2.
"""
import numpy as np
import torch
from torch import nn


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, latent_channels, 3, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv2d(latent_channels, 16, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(8, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@torch.no_grad()
def reconstruct(model: nn.Module, images: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    """Run images (N, H, W) through the model and return reconstructions (N, H, W)."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i:i + batch_size]).unsqueeze(1).to(device)
        out.append(model(x).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def anomaly_scores(images: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """s(I) = mean over pixels of (I - I_hat)^2, one number per image."""
    return ((images - recon) ** 2).mean(axis=(1, 2))


def residual_maps(images: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """R(i, j) = |I(i, j) - I_hat(i, j)|, one map per image (for the figures)."""
    return np.abs(images - recon)
