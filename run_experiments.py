"""Run all 5 controlled experiments and export CSV metrics + sample grids.

Experiments:
  1. Non-Uniform Step Allocation (Uniform, Karras, Loss-Guided, Curvature-Guided)
  2. Dynamic Stochasticity eta(t) at N=15 (Quality vs. Diversity)
  3. Dynamic CFG w(t) at N=10 and N=15
  4. Cross-Architecture Schedule Transfer (U-Net <-> DiT)
  5. Frequency-Domain (2D FFT) & Per-Class FID Failure Analysis at N=10
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion import (
    GaussianDiffusion,
    build_cdf_timesteps,
    compute_empirical_loss_profile,
    compute_trajectory_curvature_profile,
    get_karras_timesteps,
    get_uniform_timesteps,
    make_cfg_schedule,
    make_eta_schedule,
)
from metrics import (
    InceptionFeatureExtractor,
    compute_activation_stats,
    compute_fid_from_stats,
    compute_inception_score,
    compute_radial_power_spectrum,
)
from models import build_model


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all 5 Diffusion Sampling Experiments")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--num-samples", type=int, default=5000, help="Generated images per config")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--smoke-test", action="store_true", help="Fast pipeline test (100 samples, 1 seed)")
    return p.parse_args()


def load_ema_model(arch: str, ckpt_dir: str, device: torch.device) -> torch.nn.Module:
    ckpt_path = os.path.join(ckpt_dir, f"{arch}_final.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(arch, num_classes=10).to(device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_config(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    extractor: InceptionFeatureExtractor,
    real_mu: np.ndarray,
    real_sigma: np.ndarray,
    timesteps: List[int],
    num_samples: int,
    batch_size: int,
    eta_name: str = "const_0.0",
    cfg_name: str = "const",
    w_max: float = 2.0,
    seed: int = 0,
    return_all: bool = False,
) -> Dict:
    """Generate `num_samples` class-balanced images and compute FID, IS, and runtime."""
    eta_fn = make_eta_schedule(eta_name)
    cfg_fn = make_cfg_schedule(cfg_name, w_max=w_max)

    feats_list, probs_list, labels_list, imgs_list = [], [], [], []
    t0 = time.time()

    generated = 0
    batch_idx = 0
    while generated < num_samples:
        cur_b = min(batch_size, num_samples - generated)
        y = (torch.arange(generated, generated + cur_b, device=diffusion.device) % 10).long()
        imgs = diffusion.ddim_sample(
            model,
            (cur_b, 3, 32, 32),
            y,
            timesteps=timesteps,
            eta_fn=eta_fn,
            cfg_fn=cfg_fn,
            seed=seed * 10000 + batch_idx,
        )
        feats, probs = extractor(imgs)
        feats_list.append(feats)
        probs_list.append(probs)
        labels_list.append(y.cpu().numpy())
        if return_all or batch_idx == 0:
            imgs_list.append(imgs.cpu().numpy())

        generated += cur_b
        batch_idx += 1

    elapsed = time.time() - t0
    all_feats = np.concatenate(feats_list, axis=0)
    all_probs = np.concatenate(probs_list, axis=0)
    all_labels = np.concatenate(labels_list, axis=0)

    gen_mu, gen_sigma = compute_activation_stats(all_feats)
    fid = compute_fid_from_stats(real_mu, real_sigma, gen_mu, gen_sigma)
    is_mean, is_std = compute_inception_score(all_probs)

    out = {
        "fid": fid,
        "is_mean": is_mean,
        "is_std": is_std,
        "sec_per_1k": elapsed * (1000.0 / max(num_samples, 1)),
        "sample_batch": imgs_list[0][:40],  # 4 rows x 10 classes
    }
    if return_all:
        out["features"] = all_feats
        out["labels"] = all_labels
        out["images"] = np.concatenate(imgs_list, axis=0)
    return out


def compute_real_cifar_stats(
    extractor: InceptionFeatureExtractor, max_samples: int, batch_size: int
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Extract real CIFAR-10 test-set InceptionV3 stats (global & per-class) and 2D FFT."""
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    feats_list, labels_list, imgs_list = [], [], []
    seen = 0
    for x, y in tqdm(loader, desc="Real CIFAR-10 Stats"):
        feats, _ = extractor(x)
        feats_list.append(feats)
        labels_list.append(y.numpy())
        if seen < 1000:
            imgs_list.append(x.numpy())
        seen += x.shape[0]
        if seen >= max_samples:
            break

    all_feats = np.concatenate(feats_list, axis=0)[:max_samples]
    all_labels = np.concatenate(labels_list, axis=0)[:max_samples]
    real_imgs = np.concatenate(imgs_list, axis=0)[:1000]

    global_mu, global_sigma = compute_activation_stats(all_feats)
    per_class = {}
    for c in range(10):
        mask = all_labels == c
        if np.sum(mask) > 2:
            per_class[c] = compute_activation_stats(all_feats[mask])

    _, real_fft = compute_radial_power_spectrum(real_imgs)
    return global_mu, global_sigma, per_class, real_fft


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.num_samples = 100
        args.batch_size = 50
        args.seeds = [0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)

    diffusion = GaussianDiffusion(timesteps=1000, schedule="cosine", device=device)
    extractor = InceptionFeatureExtractor(device=device)

    print("1/6 Computing real CIFAR-10 reference statistics...")
    real_mu, real_sigma, real_per_class, real_fft = compute_real_cifar_stats(
        extractor, max_samples=max(args.num_samples, 1000), batch_size=args.batch_size
    )

    print("2/6 Loading trained U-Net & DiT checkpoints and computing empirical profiles...")
    models = {
        "unet": load_ema_model("unet", args.ckpt_dir, device),
        "dit": load_ema_model("dit", args.ckpt_dir, device),
    }

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    val_loader = DataLoader(
        datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm),
        batch_size=128,
        shuffle=True,
    )

    profiles = {}
    for arch, model in models.items():
        loss_prof = compute_empirical_loss_profile(
            model, diffusion, val_loader, num_grid_points=50, batches_per_t=2
        )
        curv_prof = compute_trajectory_curvature_profile(
            model, diffusion, num_samples=64, ref_steps=50, guidance_scale=2.0
        )
        profiles[arch] = {
            "loss": loss_prof.tolist(),
            "curvature": curv_prof.tolist(),
        }

    with open(os.path.join(args.out_dir, "profiles.json"), "w") as f:
        json.dump(profiles, f)

    def get_schedule(sched_name: str, nfe: int, source_arch: str = "unet") -> List[int]:
        if sched_name == "uniform":
            return get_uniform_timesteps(diffusion.T, nfe)
        if sched_name == "karras":
            return get_karras_timesteps(diffusion.T, nfe, rho=2.0)
        if sched_name == "loss_guided":
            return build_cdf_timesteps(np.array(profiles[source_arch]["loss"]), nfe)
        if sched_name == "curvature_guided":
            return build_cdf_timesteps(np.array(profiles[source_arch]["curvature"]), nfe)
        raise ValueError(sched_name)

    # ------------------------------------------------------------------
    # Experiment 1: Non-Uniform Step Allocation Sweep
    # ------------------------------------------------------------------
    print("3/6 Running Experiment 1: Non-Uniform Step Allocation...")
    exp1_rows = []
    nfes = [50, 20, 15, 10, 5] if not args.smoke_test else [20, 10]
    for sched in ["uniform", "karras", "loss_guided", "curvature_guided"]:
        for nfe in nfes:
            ts = get_schedule(sched, nfe, source_arch="unet")
            for seed in args.seeds:
                res = evaluate_config(
                    models["unet"], diffusion, extractor, real_mu, real_sigma,
                    timesteps=ts, num_samples=args.num_samples, batch_size=args.batch_size,
                    seed=seed,
                )
                exp1_rows.append({
                    "arch": "unet", "schedule": sched, "nfe": nfe, "seed": seed,
                    "fid": res["fid"], "is_mean": res["is_mean"], "sec_per_1k": res["sec_per_1k"],
                })
                if seed == args.seeds[0] and nfe == 10:
                    grid = torch.from_numpy((res["sample_batch"] + 1.0) * 0.5)
                    save_image(grid, os.path.join(args.out_dir, "samples", f"exp1_unet_{sched}_n10.png"), nrow=10)

    pd.DataFrame(exp1_rows).to_csv(os.path.join(args.out_dir, "exp1_step_allocation.csv"), index=False)

    # ------------------------------------------------------------------
    # Experiment 2: Dynamic Stochasticity eta(t) at N=15
    # ------------------------------------------------------------------
    print("4/6 Running Experiment 2: Dynamic Stochasticity eta(t)...")
    exp2_rows = []
    ts_15 = get_schedule("uniform", 15, source_arch="unet")
    for eta_name in ["const_0.0", "const_0.5", "const_1.0", "annealed", "reverse_annealed", "mid_peak"]:
        for seed in args.seeds:
            res = evaluate_config(
                models["unet"], diffusion, extractor, real_mu, real_sigma,
                timesteps=ts_15, num_samples=args.num_samples, batch_size=args.batch_size,
                eta_name=eta_name, seed=seed,
            )
            exp2_rows.append({
                "eta_schedule": eta_name, "nfe": 15, "seed": seed,
                "fid": res["fid"], "is_mean": res["is_mean"], "is_std": res["is_std"],
            })

    pd.DataFrame(exp2_rows).to_csv(os.path.join(args.out_dir, "exp2_dynamic_eta.csv"), index=False)

    # ------------------------------------------------------------------
    # Experiment 3: Dynamic CFG Scheduling w(t) at N=10 and N=15
    # ------------------------------------------------------------------
    print("5/6 Running Experiment 3: Dynamic CFG w(t)...")
    exp3_rows = []
    for nfe in [10, 15]:
        ts = get_schedule("uniform", nfe, source_arch="unet")
        for cfg_name in ["const", "interval", "decaying"]:
            for seed in args.seeds:
                res = evaluate_config(
                    models["unet"], diffusion, extractor, real_mu, real_sigma,
                    timesteps=ts, num_samples=args.num_samples, batch_size=args.batch_size,
                    cfg_name=cfg_name, w_max=2.0, seed=seed,
                )
                exp3_rows.append({
                    "cfg_schedule": cfg_name, "nfe": nfe, "seed": seed,
                    "fid": res["fid"], "is_mean": res["is_mean"],
                })

    pd.DataFrame(exp3_rows).to_csv(os.path.join(args.out_dir, "exp3_dynamic_cfg.csv"), index=False)

    # ------------------------------------------------------------------
    # Experiment 4: U-Net vs. DiT Cross-Architecture Schedule Transfer
    # ------------------------------------------------------------------
    print("6/6 Running Experiments 4 & 5: Schedule Transfer + FFT & Per-Class Analysis...")
    exp4_rows = []
    for target_arch in ["unet", "dit"]:
        for source_arch in ["unet", "dit"]:
            for sched in ["uniform", "loss_guided", "curvature_guided"]:
                if sched == "uniform" and source_arch != target_arch:
                    continue
                ts = get_schedule(sched, 15, source_arch=source_arch)
                res = evaluate_config(
                    models[target_arch], diffusion, extractor, real_mu, real_sigma,
                    timesteps=ts, num_samples=args.num_samples, batch_size=args.batch_size,
                    seed=args.seeds[0],
                )
                exp4_rows.append({
                    "target_arch": target_arch,
                    "source_arch": "none" if sched == "uniform" else source_arch,
                    "schedule": sched,
                    "nfe": 15,
                    "fid": res["fid"],
                    "is_mean": res["is_mean"],
                })

    pd.DataFrame(exp4_rows).to_csv(os.path.join(args.out_dir, "exp4_schedule_transfer.csv"), index=False)

    # ------------------------------------------------------------------
    # Experiment 5: 2D FFT Radial Power Spectra & Per-Class FID at N=10
    # ------------------------------------------------------------------
    fft_dict = {"real": real_fft}
    per_class_rows = []
    for sched in ["uniform", "curvature_guided"]:
        ts = get_schedule(sched, 10, source_arch="unet")
        res = evaluate_config(
            models["unet"], diffusion, extractor, real_mu, real_sigma,
            timesteps=ts, num_samples=args.num_samples, batch_size=args.batch_size,
            seed=args.seeds[0], return_all=True,
        )
        radii, gen_fft = compute_radial_power_spectrum(res["images"][:1000])
        fft_dict["radii"] = radii
        fft_dict[f"unet_{sched}_n10"] = gen_fft

        for c in range(10):
            mask = res["labels"] == c
            if np.sum(mask) > 2 and c in real_per_class:
                g_mu, g_sig = compute_activation_stats(res["features"][mask])
                r_mu, r_sig = real_per_class[c]
                c_fid = compute_fid_from_stats(r_mu, r_sig, g_mu, g_sig)
                per_class_rows.append({
                    "schedule": sched, "class_id": c, "class_name": CIFAR10_CLASSES[c], "fid": c_fid
                })

    np.savez(os.path.join(args.out_dir, "exp5_fft_spectra.npz"), **fft_dict)
    pd.DataFrame(per_class_rows).to_csv(os.path.join(args.out_dir, "exp5_per_class_fid.csv"), index=False)
    print(f"All experiments complete! Results saved to ./{args.out_dir}/")


if __name__ == "__main__":
    main()
