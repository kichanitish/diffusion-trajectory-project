"""Train Class-Conditional U-Net or DiT on CIFAR-10 with BF16 & EMA."""

from __future__ import annotations

import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion import GaussianDiffusion, get_uniform_timesteps
from models import EMAModel, build_model, count_parameters


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CIFAR-10 Diffusion Model (U-Net or DiT)")
    p.add_argument("--arch", type=str, required=True, choices=["unet", "dit"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--cfg-drop-prob", type=float, default=0.1)
    p.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out-dir", type=str, default="checkpoints")
    p.add_argument("--sample-dir", type=str, default="results/train_samples",
                   help="Directory for training sample grids")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Run 2 quick epochs on 512 images")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    # CIFAR-10 normalized to [-1, 1]
    tfm = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm)
    if args.smoke_test:
        train_ds = Subset(train_ds, range(512))
        args.epochs = 2
        args.batch_size = 64

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = build_model(args.arch, num_classes=10).to(device)
    n_params = count_parameters(model)
    print(f"[{args.arch.upper()}] Parameters: {n_params / 1e6:.2f}M | Device: {device}")

    ema = EMAModel(model, decay=args.ema_decay)
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    diffusion = GaussianDiffusion(timesteps=args.timesteps, schedule=args.schedule, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    log_path = os.path.join(args.out_dir, f"{args.arch}_train_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "lr", "elapsed_sec"])

    use_bf16 = args.bf16 and device.type == "cuda"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"{args.arch.upper()} Ep {epoch}/{args.epochs}", leave=False)

        for x0, y in pbar:
            x0, y = x0.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = diffusion.training_loss(
                    model, x0, y, cfg_drop_prob=args.cfg_drop_prob, num_classes=10
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = running_loss / max(len(loader), 1)
        elapsed = time.time() - t0
        cur_lr = scheduler.get_last_lr()[0]

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{avg_loss:.6f}", f"{cur_lr:.6e}", f"{elapsed:.1f}"])

        if epoch % 25 == 0 or epoch == args.epochs:
            print(f"[{args.arch.upper()}] Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Time: {elapsed/60:.1f}m")
            # Save a quick 20-step DDIM visual check (2 rows x 10 classes)
            y_vis = torch.arange(10, device=device).repeat(2)
            ts = get_uniform_timesteps(args.timesteps, 20)
            samples = diffusion.ddim_sample(
                ema.ema_model, (20, 3, 32, 32), y_vis, ts, seed=args.seed
            )
            save_image(
                (samples + 1.0) * 0.5,
                os.path.join(args.sample_dir, f"{args.arch}_ep{epoch:03d}.png"),
                nrow=10,
            )

    ckpt_path = os.path.join(args.out_dir, f"{args.arch}_final.pt")
    raw_state = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
    torch.save(
        {
            "arch": args.arch,
            "model": raw_state,
            "ema_model": ema.state_dict(),
            "args": vars(args),
            "params": n_params,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
