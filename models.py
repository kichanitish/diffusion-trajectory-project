"""Class-Conditional U-Net and DiT architectures for CIFAR-10 (32x32).

Both models implement identical forward signatures:
    eps_pred = model(x, t, y)
where:
    x: (B, 3, 32, 32) noisy image tensor in [-1, 1]
    t: (B,) integer timesteps in [0, T - 1]
    y: (B,) integer class labels in [0, num_classes], where `num_classes`
       is reserved as the null/unconditional token for Classifier-Free Guidance.
"""

from __future__ import annotations

import copy
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int, max_period: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / max(half, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ============================================================================
# Architecture A: Class-Conditional U-Net (~22.31M parameters)
# ============================================================================

class ResBlock(nn.Module):
    """Residual block with FiLM-style scale/shift conditioning from (t, y)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        dropout: float = 0.1,
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SpatialSelfAttention(nn.Module):
    """Multi-head spatial self-attention over (H * W) feature tokens."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # Transpose to (B, heads, seq_len, head_dim) for PyTorch SDPA
        q, k, v = q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class ClassConditionalUNet(nn.Module):
    """3-stage U-Net for 32x32 RGB images with self-attention at 16x16 and 8x8."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 96,
        channel_mults: Tuple[int, ...] = (1, 2, 2, 2),
        num_classes: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        cond_dim = base_channels * 4

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # Index `num_classes` is reserved for the unconditional (null) CFG token
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        self.in_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Encoder path
        self.downs = nn.ModuleList()
        chs = [base_channels]
        curr_ch = base_channels
        res = 32
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(2):
                block = ResBlock(curr_ch, out_ch, cond_dim, dropout=dropout)
                attn = SpatialSelfAttention(out_ch) if res in (16, 8) else nn.Identity()
                self.downs.append(nn.ModuleList([block, attn]))
                curr_ch = out_ch
                chs.append(curr_ch)
            if level != len(channel_mults) - 1:
                self.downs.append(
                    nn.ModuleList([nn.Conv2d(curr_ch, curr_ch, kernel_size=3, stride=2, padding=1)])
                )
                chs.append(curr_ch)
                res //= 2

        # Bottleneck (4x4)
        self.mid_block1 = ResBlock(curr_ch, curr_ch, cond_dim, dropout=dropout)
        self.mid_attn = SpatialSelfAttention(curr_ch)
        self.mid_block2 = ResBlock(curr_ch, curr_ch, cond_dim, dropout=dropout)

        # Decoder path
        self.ups = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for _ in range(3):
                skip_ch = chs.pop()
                block = ResBlock(curr_ch + skip_ch, out_ch, cond_dim, dropout=dropout)
                attn = SpatialSelfAttention(out_ch) if res in (16, 8) else nn.Identity()
                self.ups.append(nn.ModuleList([block, attn]))
                curr_ch = out_ch
            if level != 0:
                self.ups.append(
                    nn.ModuleList([
                        nn.Sequential(
                            nn.Upsample(scale_factor=2, mode="nearest"),
                            nn.Conv2d(curr_ch, curr_ch, kernel_size=3, padding=1),
                        )
                    ])
                )
                res *= 2

        self.out_norm = nn.GroupNorm(8, curr_ch)
        self.out_conv = nn.Conv2d(curr_ch, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t) + self.class_emb(y)
        h = self.in_conv(x)
        skips = [h]

        for module_list in self.downs:
            if len(module_list) == 2:
                block, attn = module_list
                h = attn(block(h, cond))
            else:
                h = module_list[0](h)
            skips.append(h)

        h = self.mid_block2(self.mid_attn(self.mid_block1(h, cond)), cond)

        for module_list in self.ups:
            if len(module_list) == 2:
                block, attn = module_list
                h = torch.cat([h, skips.pop()], dim=1)
                h = attn(block(h, cond))
            else:
                h = module_list[0](h)

        return self.out_conv(F.silu(self.out_norm(h)))


# ============================================================================
# Architecture B: Class-Conditional DiT (~27.30M parameters)
# ============================================================================

def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Transformer block with Adaptive Layer Norm Zero (adaLN-Zero)."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        # Predicts (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        b, n, c = h.shape
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn_out)

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class ClassConditionalDiT(nn.Module):
    """Diffusion Transformer (Peebles & Xie, 2023) sized for 32x32 CIFAR-10."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 3,
        hidden_dim: int = 384,
        depth: int = 10,
        num_heads: int = 6,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(
            in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, hidden_dim)

        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(depth)])

        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        self.final_linear = nn.Linear(hidden_dim, patch_size * patch_size * in_channels)
        # Zero-initialize output head so initial prediction is near zero
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        g = self.grid_size
        c = self.in_channels
        x = x.reshape(x.shape[0], g, g, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(x.shape[0], c, g * p, g * p)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        cond = self.time_mlp(t) + self.class_emb(y)
        for block in self.blocks:
            tokens = block(tokens, cond)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        tokens = _modulate(self.final_norm(tokens), shift, scale)
        patches = self.final_linear(tokens)
        return self._unpatchify(patches)


# ============================================================================
# Utilities: Factory, Parameter Counting, and EMA
# ============================================================================

def build_model(arch: str, num_classes: int = 10) -> nn.Module:
    """Instantiate the U-Net or DiT backbone."""
    arch = arch.lower()
    if arch == "unet":
        return ClassConditionalUNet(
            in_channels=3,
            base_channels=96,
            channel_mults=(1, 2, 2, 2),
            num_classes=num_classes,
            dropout=0.1,
        )
    if arch == "dit":
        return ClassConditionalDiT(
            img_size=32,
            patch_size=2,
            in_channels=3,
            hidden_dim=384,
            depth=10,
            num_heads=6,
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown architecture '{arch}'. Expected 'unet' or 'dit'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EMAModel:
    """Maintains an Exponential Moving Average shadow copy of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.9995) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        # Handle torch.compile wrapped models cleanly
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        for ema_p, p in zip(self.ema_model.parameters(), raw_model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    def state_dict(self) -> dict:
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.ema_model.load_state_dict(state_dict)
