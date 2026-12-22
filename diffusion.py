"""Gaussian Diffusion process, DDIM sampling, and Trajectory-Guided Scheduling.

Implements:
1. Cosine & Linear noise schedules (Nichol & Dhariwal, 2021; Ho et al., 2020).
2. Non-uniform timestep allocation strategies:
   - Uniform spacing
   - Karras / Quadratic spacing
   - Empirical Loss-Guided (inverse-CDF of per-timestep validation MSE)
   - Trajectory-Curvature-Guided (inverse-CDF of denoising trajectory curvature)
3. Dynamic stochasticity schedules eta(t) and Dynamic CFG schedules w(t).
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Nichol & Dhariwal (2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999).float()


def linear_beta_schedule(
    timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02
) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


class GaussianDiffusion:
    """Manages forward noising, training loss, and flexible DDIM reverse sampling."""

    def __init__(
        self,
        timesteps: int = 1000,
        schedule: str = "cosine",
        device: torch.device | str = "cpu",
    ) -> None:
        self.T = timesteps
        self.device = torch.device(device)

        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        elif schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule '{schedule}'.")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas.to(self.device)
        self.alphas = alphas.to(self.device)
        self.alphas_cumprod = alphas_cumprod.to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_ab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_ab * x0 + sqrt_one_minus_ab * noise

    def training_loss(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        y: torch.Tensor,
        cfg_drop_prob: float = 0.1,
        num_classes: int = 10,
    ) -> torch.Tensor:
        """Standard epsilon-prediction MSE loss with random label dropout for CFG."""
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        # Replace class label with null token (`num_classes`) with probability cfg_drop_prob
        drop_mask = torch.rand(b, device=x0.device) < cfg_drop_prob
        y_in = torch.where(drop_mask, torch.full_like(y, num_classes), y)

        eps_pred = model(xt, t, y_in)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def predict_eps_cfg(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        guidance_scale: float,
        num_classes: int = 10,
    ) -> torch.Tensor:
        """Batched Classifier-Free Guidance noise prediction."""
        if abs(guidance_scale - 1.0) < 1e-6:
            return model(xt, t, y)
        b = xt.shape[0]
        x_in = torch.cat([xt, xt], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_null = torch.full_like(y, num_classes)
        y_in = torch.cat([y, y_null], dim=0)
        eps_cond, eps_uncond = model(x_in, t_in, y_in).chunk(2, dim=0)
        return eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        y: torch.Tensor,
        timesteps: Sequence[int],
        eta_fn: Callable[[float], float] = lambda u: 0.0,
        cfg_fn: Callable[[float], float] = lambda u: 2.0,
        num_classes: int = 10,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Generalized DDIM sampler supporting non-uniform timesteps, eta(t), and w(t).

        Args:
            model: Trained noise-prediction network.
            shape: Output tensor shape (B, C, H, W).
            y: Class labels of shape (B,).
            timesteps: Strictly decreasing sequence of integer timesteps in [0, T-1].
            eta_fn: Maps normalized noise level u = t / (T - 1) in [0, 1] -> eta >= 0.
            cfg_fn: Maps normalized noise level u = t / (T - 1) in [0, 1] -> guidance w >= 1.
            num_classes: Number of classes (null token index).
            seed: Optional RNG seed for reproducible noise draws.
        """
        device = self.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        x = torch.randn(shape, device=device, generator=gen)
        b = shape[0]
        ts = list(timesteps)

        for i, t_cur in enumerate(ts):
            t_next = ts[i + 1] if i + 1 < len(ts) else -1
            t_tensor = torch.full((b,), t_cur, device=device, dtype=torch.long)

            u = t_cur / max(self.T - 1, 1)
            w = float(cfg_fn(u))
            eta = float(eta_fn(u))

            eps = self.predict_eps_cfg(model, x, t_tensor, y, w, num_classes=num_classes)

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_next = (
                self.alphas_cumprod[t_next]
                if t_next >= 0
                else torch.tensor(1.0, device=device)
            )

            # Predicted clean image x0_hat, clamped to valid pixel range [-1, 1]
            x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            # DDIM variance sigma_t controlled by eta(t)
            sigma = eta * torch.sqrt(
                torch.clamp(
                    (1.0 - alpha_bar_next) / (1.0 - alpha_bar_t)
                    * (1.0 - alpha_bar_t / alpha_bar_next),
                    min=0.0,
                )
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_next - sigma ** 2, min=0.0)) * eps
            noise = (
                torch.randn(shape, device=device, generator=gen)
                if (t_next >= 0 and eta > 0.0)
                else 0.0
            )
            x = torch.sqrt(alpha_bar_next) * x0_pred + dir_xt + sigma * noise

        return x


# ============================================================================
# Timestep Allocation Strategies (Experiment 1 & Experiment 4)
# ============================================================================

def get_uniform_timesteps(T: int, num_steps: int) -> List[int]:
    """Uniformly spaced integer timesteps in descending order."""
    ts = np.linspace(T - 1, 0, num_steps)
    return [int(round(t)) for t in ts]


def get_karras_timesteps(T: int, num_steps: int, rho: float = 2.0) -> List[int]:
    """Polynomial/Karras-style spacing concentrating more steps near t=0 (low noise)."""
    u = np.linspace(1.0, 0.0, num_steps)
    ts = (u ** rho) * (T - 1)
    # Ensure strictly unique descending integers
    return _deduplicate_descending(ts, T)


def _deduplicate_descending(ts_float: np.ndarray, T: int) -> List[int]:
    """Round float timesteps to strictly decreasing unique integers in [0, T-1]."""
    ts = [int(np.clip(round(float(v)), 0, T - 1)) for v in ts_float]
    for i in range(1, len(ts)):
        if ts[i] >= ts[i - 1]:
            ts[i] = max(0, ts[i - 1] - 1)
    return ts


def build_cdf_timesteps(profile: np.ndarray, num_steps: int) -> List[int]:
    """Allocate `num_steps` timesteps via inverse-CDF of a non-negative importance profile.

    Regions where `profile[t]` is larger receive denser timestep placement.
    """
    T = len(profile)
    # Add a small uniform floor so no region is completely starved of steps
    weights = np.maximum(profile, 0.0) + 1e-3 * np.mean(profile)
    cdf = np.cumsum(weights)
    cdf = (cdf - cdf[0]) / max(cdf[-1] - cdf[0], 1e-12)

    quantiles = np.linspace(1.0, 0.0, num_steps)
    ts = np.interp(quantiles, cdf, np.arange(T))
    return _deduplicate_descending(ts, T)


@torch.no_grad()
def compute_empirical_loss_profile(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    dataloader: torch.utils.data.DataLoader,
    num_grid_points: int = 50,
    batches_per_t: int = 2,
    num_classes: int = 10,
) -> np.ndarray:
    """Measure validation epsilon-MSE across timesteps and interpolate to length T."""
    model.eval()
    grid_ts = np.linspace(0, diffusion.T - 1, num_grid_points, dtype=int)
    grid_losses = np.zeros(num_grid_points, dtype=np.float64)

    cached_batches = []
    for i, (x0, y) in enumerate(dataloader):
        if i >= batches_per_t:
            break
        cached_batches.append((x0.to(diffusion.device), y.to(diffusion.device)))

    for idx, t_val in enumerate(grid_ts):
        losses = []
        for x0, y in cached_batches:
            t_tensor = torch.full((x0.shape[0],), int(t_val), device=diffusion.device, dtype=torch.long)
            noise = torch.randn_like(x0)
            xt = diffusion.q_sample(x0, t_tensor, noise)
            eps_pred = model(xt, t_tensor, y)
            losses.append(F.mse_loss(eps_pred, noise).item())
        grid_losses[idx] = float(np.mean(losses))

    return np.interp(np.arange(diffusion.T), grid_ts, grid_losses)


@torch.no_grad()
def compute_trajectory_curvature_profile(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    num_samples: int = 64,
    ref_steps: int = 50,
    guidance_scale: float = 2.0,
    num_classes: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Estimate denoising trajectory curvature ||x0_hat(t_k) - x0_hat(t_{k+1})|| / dt.

    High curvature indicates regions where the predicted clean-image manifold bends
    sharply and larger step sizes incur greater discretization error.
    """
    model.eval()
    device = diffusion.device
    gen = torch.Generator(device=device).manual_seed(seed)
    ts = get_uniform_timesteps(diffusion.T, ref_steps)

    x = torch.randn((num_samples, 3, 32, 32), device=device, generator=gen)
    y = torch.arange(num_samples, device=device) % num_classes

    x0_preds = []
    for i, t_cur in enumerate(ts):
        t_next = ts[i + 1] if i + 1 < len(ts) else -1
        t_tensor = torch.full((num_samples,), t_cur, device=device, dtype=torch.long)
        eps = diffusion.predict_eps_cfg(model, x, t_tensor, y, guidance_scale, num_classes)
        ab_t = diffusion.alphas_cumprod[t_cur]
        ab_next = diffusion.alphas_cumprod[t_next] if t_next >= 0 else torch.tensor(1.0, device=device)

        x0_hat = ((x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)).clamp(-1.0, 1.0)
        x0_preds.append(x0_hat)
        x = torch.sqrt(ab_next) * x0_hat + torch.sqrt(1.0 - ab_next) * eps

    # Compute L2 change in predicted x0 between consecutive reference steps
    curv_ts = []
    curv_vals = []
    for i in range(len(ts) - 1):
        dt = max(abs(ts[i] - ts[i + 1]), 1)
        diff = (x0_preds[i + 1] - x0_preds[i]).flatten(1).norm(dim=1).mean().item()
        curv_ts.append(0.5 * (ts[i] + ts[i + 1]))
        curv_vals.append(diff / dt)

    # Sort ascending by timestep for np.interp
    order = np.argsort(curv_ts)
    return np.interp(np.arange(diffusion.T), np.array(curv_ts)[order], np.array(curv_vals)[order])


# ============================================================================
# Dynamic Stochasticity eta(t) & Dynamic CFG w(t) Schedules (Exp 2 & Exp 3)
# ============================================================================

def make_eta_schedule(name: str) -> Callable[[float], float]:
    """Return eta(u) where u = t / (T - 1) in [0, 1] (u=1 is pure noise, u=0 is clean)."""
    if name == "const_0.0":
        return lambda u: 0.0
    if name == "const_0.5":
        return lambda u: 0.5
    if name == "const_1.0":
        return lambda u: 1.0
    if name == "annealed":
        # Stochastic early (high u) for diversity, deterministic late (low u) for crispness
        return lambda u: float(u)
    if name == "reverse_annealed":
        return lambda u: float(1.0 - u)
    if name == "mid_peak":
        # Peaks at intermediate noise (u = 0.5) where semantic structure forms
        return lambda u: float(math.sin(math.pi * u))
    raise ValueError(f"Unknown eta schedule: {name}")


def make_cfg_schedule(name: str, w_max: float = 2.0) -> Callable[[float], float]:
    """Return guidance scale w(u) where u = t / (T - 1) in [0, 1]."""
    if name == "const":
        return lambda u: float(w_max)
    if name == "interval":
        # Apply guidance only in the semantic formation band [0.15, 0.75]
        return lambda u: float(w_max) if (0.15 <= u <= 0.75) else 1.0
    if name == "decaying":
        # Strong guidance early, linearly decaying to w=1.0 (unmodified) near t=0
        return lambda u: 1.0 + (w_max - 1.0) * float(u)
    raise ValueError(f"Unknown CFG schedule: {name}")
