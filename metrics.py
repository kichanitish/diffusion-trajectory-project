"""Quantitative evaluation metrics: InceptionV3 FID, IS, Per-Class FID, and 2D FFT."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights


class InceptionFeatureExtractor(nn.Module):
    """Extracts 2048-d pool3 features (for FID) and 1000-d class probabilities (for IS)."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        net = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
        net.eval()
        self.net = net.to(self.device)
        self._features = None

        # Register hook on avgpool to capture 2048-d representation alongside logits
        def _hook(_module, _inp, out):
            self._features = out.flatten(1)

        self.net.avgpool.register_forward_hook(_hook)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Accepts images in [-1, 1], returns (features_2048, probs_1000) as numpy arrays."""
        x = (x.to(self.device) + 1.0) * 0.5  # [-1, 1] -> [0, 1]
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        logits = self.net(x)
        probs = F.softmax(logits, dim=-1)
        return self._features.cpu().numpy(), probs.cpu().numpy()


def compute_activation_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def compute_fid_from_stats(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Numerically stable Fréchet Inception Distance between two Gaussians."""
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(fid, 0.0)


def compute_inception_score(probs: np.ndarray, splits: int = 10) -> Tuple[float, float]:
    """Compute mean and std of Inception Score across `splits` shards."""
    scores = []
    n = probs.shape[0]
    actual_splits = min(splits, max(n // 2, 1))
    for i in range(actual_splits):
        part = probs[i * n // actual_splits : (i + 1) * n // actual_splits]
        py = np.mean(part, axis=0, keepdims=True)
        kl = part * (np.log(part + 1e-12) - np.log(py + 1e-12))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def compute_radial_power_spectrum(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged 2D FFT power spectrum for a batch of images.

    Args:
        images: Array of shape (N, C, H, W) in [-1, 1].
    Returns:
        radii: Integer spatial frequency bins [0, 1, ..., H//2].
        radial_power: Mean power spectrum of channel-averaged images (not log-transformed).
    """
    # Convert to grayscale luminance or average across RGB channels
    gray = images.mean(axis=1)  # (N, H, W)
    fft2 = np.fft.fftshift(np.fft.fft2(gray, axes=(-2, -1)), axes=(-2, -1))
    power = np.abs(fft2) ** 2
    mean_power = power.mean(axis=0)  # (H, W)

    h, w = mean_power.shape
    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.indices((h, w))
    r = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2).astype(int)

    max_r = min(cy, cx)
    radial_profile = np.zeros(max_r + 1, dtype=np.float64)
    for radius in range(max_r + 1):
        mask = r == radius
        if np.any(mask):
            radial_profile[radius] = mean_power[mask].mean()

    return np.arange(max_r + 1), radial_profile
