import argparse
import csv
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval import y_metrics
from load import DIV2KDataset, DIV2KValDataset
from loss import CharbonnierLoss, FFTLoss, VGGLoss
from model import Discriminator, Generator, build_generator_from_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def freeze_discriminator_for_g(netD: nn.Module):
    """
    Disable parameter gradients and freeze BatchNorm running-stat updates on netD
    during the Generator backward pass so running statistics are not updated twice per step.
    """
    saved_momentums: list[tuple[nn.modules.batchnorm._BatchNorm, float | None]] = []
    for p in netD.parameters():
        p.requires_grad = False
    for m in netD.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved_momentums.append((m, m.momentum))
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, mom in saved_momentums:
            m.momentum = mom
        for p in netD.parameters():
            p.requires_grad = True


def parse_args():
    parser = argparse.ArgumentParser(description="Train SRGAN Super-Resolution Model")
    parser.add_argument("--scale_factor", default=4, type=int, choices=[2, 3, 4, 8], help="Super-resolution upscale factor")
    parser.add_argument("--train_crop_size", default=160, type=int, help="Training HR crop size")
    parser.add_argument("--val_crop_size", default=256, type=int, help="Validation HR crop size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (0 is fastest when cached in RAM)")
    parser.add_argument("--pixel_weight", type=float, default=1.0, help="Weight for Charbonnier pixel loss (use 1.0 for Phase 1, ~0.01 for Phase 2)")
    parser.add_argument("--gan_weight", type=float, default=0.0, help="Weight for RaGAN loss (set 0.0 for Phase 1, ~5e-3 for Phase 2)")
    parser.add_argument("--vgg_weight", type=float, default=0.0, help="Weight for VGG19 perceptual L1 loss (0.0 for Phase 1, ~1.0 for Phase 2)")
    parser.add_argument("--fft_weight", type=float, default=0.05, help="Weight for frequency-domain FFT loss")
    parser.add_argument("--num_res_blocks", type=int, default=12, help="Residual blocks in the generator")
    parser.add_argument("--use_bn", action="store_true", help="Use legacy BatchNorm in generator")
    parser.add_argument("--no_ca", action="store_true", help="Disable Channel Attention in residual blocks")
    parser.add_argument("--no_amp", action="store_true", help="Disable Automatic Mixed Precision (AMP)")
    parser.add_argument("--no_cache", action="store_true", help="Disable caching dataset tensors in RAM")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--load_checkpoint", type=str, default="", help="Path to pre-trained generator checkpoint")
    parser.add_argument("--load_d_checkpoint", type=str, default="", help="Path to pre-trained discriminator checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory for per-epoch checkpoints and logs")
    parser.add_argument("--epochs_dir", type=str, default="epochs", help="Directory for validation preview PNGs")
    parser.add_argument(
        "--export_weights",
        action="store_true",
        help="Also export best checkpoint into weights/netG_phase1.pth or weights/netG_phase2.pth",
    )
    parser.add_argument("--data_root", type=str, default=".", help="Folder that contains the extracted DIV2K_* folders")
    return parser.parse_args()


def tensor_to_uint8_np(t_01: torch.Tensor) -> np.ndarray:
    """Convert [1, 3, H, W] float tensor in [0, 1] to HxWx3 uint8 numpy array."""
    arr = (t_01.squeeze(0).clamp(0.0, 1.0) * 255.0).round().byte()
    return arr.permute(1, 2, 0).cpu().numpy()


def main():
    opt = parse_args()
    seed_everything(opt.seed)
    torch.backends.cudnn.benchmark = True

    os.makedirs(opt.epochs_dir, exist_ok=True)
    os.makedirs(opt.checkpoint_dir, exist_ok=True)
    if opt.export_weights:
        os.makedirs("weights", exist_ok=True)

    # 1. Datasets & Loaders
    train_hr = os.path.join(opt.data_root, "DIV2K_train_HR", "DIV2K_train_HR")
    train_lr = os.path.join(opt.data_root, f"DIV2K_train_LR_bicubic_X{opt.scale_factor}", f"X{opt.scale_factor}")
    valid_hr = os.path.join(opt.data_root, "DIV2K_valid_HR", "DIV2K_valid_HR")
    valid_lr = os.path.join(opt.data_root, f"DIV2K_valid_LR_bicubic_X{opt.scale_factor}", f"X{opt.scale_factor}")

    cache_in_ram = not opt.no_cache
    # Enable RGB channel permutation during Phase 1 (pure pixel/frequency reconstruction)
    rgb_shuffle = opt.gan_weight == 0.0 and opt.vgg_weight == 0.0

    train_set = DIV2KDataset(
        hr_dir=train_hr,
        lr_dir=train_lr,
        hr_crop_size=opt.train_crop_size,
        scale_factor=opt.scale_factor,
        cache_in_ram=cache_in_ram,
        rgb_shuffle=rgb_shuffle,
    )
    val_set = DIV2KValDataset(
        hr_dir=valid_hr,
        lr_dir=valid_lr,
        hr_crop_size=opt.val_crop_size,
        scale_factor=opt.scale_factor,
        cache_in_ram=cache_in_ram,
    )

    loader_kwargs = {}
    if opt.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_set) >= opt.batch_size),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        dataset=val_set,
        batch_size=1,
        shuffle=False,
        num_workers=0 if cache_in_ram else min(2, opt.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    # 2. Networks
    if opt.load_checkpoint:
        netG = build_generator_from_checkpoint(
            checkpoint_path=opt.load_checkpoint,
            scale_factor=opt.scale_factor,
            num_res_blocks=opt.num_res_blocks,
            device=device,
        )
        print(
            f"Loaded pre-trained Generator weights from {opt.load_checkpoint} "
            f"(blocks={len(netG.res_blocks)}, use_bn={netG.use_bn}, use_ca={netG.use_ca})"
        )
    else:
        netG = Generator(
            scale_factor=opt.scale_factor,
            num_res_blocks=opt.num_res_blocks,
            use_bn=opt.use_bn,
            use_ca=not opt.no_ca,
        ).to(device)

    print(f"Generator parameters    : {sum(p.numel() for p in netG.parameters()):,}")

    use_gan = opt.gan_weight > 0.0
    if use_gan:
        netD = Discriminator(use_spectral_norm=True).to(device)
        if opt.load_d_checkpoint:
            netD.load_state_dict(torch.load(opt.load_d_checkpoint, map_location=device, weights_only=True))
            print(f"Loaded pre-trained Discriminator weights from {opt.load_d_checkpoint}")
        print(f"Discriminator parameters: {sum(p.numel() for p in netD.parameters()):,}")
        optimizerD = optim.AdamW(netD.parameters(), lr=opt.lr, betas=(0.5, 0.999), weight_decay=1e-4)
        schedulerD = optim.lr_scheduler.CosineAnnealingLR(optimizerD, T_max=opt.epochs, eta_min=1e-6)
    else:
        netD = None
        optimizerD = None
        schedulerD = None

    # 3. Optimizers & AMP Scaler
    optimizerG = optim.AdamW(netG.parameters(), lr=opt.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    schedulerG = optim.lr_scheduler.CosineAnnealingLR(optimizerG, T_max=opt.epochs, eta_min=1e-6)

    use_amp = (device.type == "cuda") and (not opt.no_amp)
    scalerG = torch.amp.GradScaler("cuda", enabled=use_amp)
    scalerD = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 4. Loss Functions
    criterion_gan = nn.BCEWithLogitsLoss().to(device) if use_gan else None
    criterion_pixel = CharbonnierLoss(eps=1e-3).to(device)
    criterion_fft = FFTLoss().to(device) if opt.fft_weight > 0.0 else None
    criterion_vgg = VGGLoss(before_activation=True).to(device) if opt.vgg_weight > 0.0 else None

    log_rows: list[dict[str, float | int]] = []
    log_csv_path = os.path.join(opt.checkpoint_dir, "train_log.csv")
    best_psnr = -float("inf")

    # 5. Training & Validation Loop
    for epoch in range(1, opt.epochs + 1):
        train_bar = tqdm(train_loader, leave=False)
        running_results = {"batch_sizes": 0, "d_loss": 0.0, "g_loss": 0.0}

        netG.train()
        if use_gan and netD is not None:
            netD.train()

        for lr_img, hr_img in train_bar:
            batch_size = lr_img.size(0)
            running_results["batch_sizes"] += batch_size

            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                fake_img = netG(lr_img)

            # Update Discriminator (Relativistic Average GAN loss)
            if use_gan and netD is not None and optimizerD is not None and criterion_gan is not None:
                optimizerD.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    real_out = netD(hr_img)
                    fake_out = netD(fake_img.detach())
                    d_loss_real = criterion_gan(real_out - fake_out.mean(), torch.ones_like(real_out))
                    d_loss_fake = criterion_gan(fake_out - real_out.mean(), torch.zeros_like(fake_out))
                    d_loss = (d_loss_real + d_loss_fake) / 2.0

                scalerD.scale(d_loss).backward()
                scalerD.unscale_(optimizerD)
                torch.nn.utils.clip_grad_norm_(netD.parameters(), max_norm=1.0)
                scalerD.step(optimizerD)
                scalerD.update()
            else:
                d_loss = torch.tensor(0.0, device=device)

            # Update Generator
            optimizerG.zero_grad(set_to_none=True)

            if use_gan and netD is not None and criterion_gan is not None:
                with freeze_discriminator_for_g(netD):
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        g_loss = opt.pixel_weight * criterion_pixel(fake_img, hr_img)
                        if criterion_fft is not None:
                            g_loss = g_loss + opt.fft_weight * criterion_fft(fake_img, hr_img)
                        if criterion_vgg is not None:
                            g_loss = g_loss + opt.vgg_weight * criterion_vgg(fake_img, hr_img)

                        with torch.no_grad():
                            real_out_for_g = netD(hr_img)
                        fake_out_for_g = netD(fake_img)
                        g_gan_loss = (
                            criterion_gan(fake_out_for_g - real_out_for_g.mean(), torch.ones_like(fake_out_for_g))
                            + criterion_gan(real_out_for_g - fake_out_for_g.mean(), torch.zeros_like(real_out_for_g))
                        ) / 2.0
                        g_loss = g_loss + opt.gan_weight * g_gan_loss

                    scalerG.scale(g_loss).backward()
            else:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    g_loss = opt.pixel_weight * criterion_pixel(fake_img, hr_img)
                    if criterion_fft is not None:
                        g_loss = g_loss + opt.fft_weight * criterion_fft(fake_img, hr_img)
                    if criterion_vgg is not None:
                        g_loss = g_loss + opt.vgg_weight * criterion_vgg(fake_img, hr_img)

                scalerG.scale(g_loss).backward()

            scalerG.unscale_(optimizerG)
            torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=1.0)
            scalerG.step(optimizerG)
            scalerG.update()

            running_results["d_loss"] += d_loss.item() * batch_size
            running_results["g_loss"] += g_loss.item() * batch_size

            train_bar.set_description(
                desc=f"[{epoch}/{opt.epochs}] Loss_D: {d_loss.item():.4f} Loss_G: {g_loss.item():.4f}"
            )

        # Validation (exact 8-bit rounded Y-channel PSNR & SSIM with border crop matching eval.py)
        netG.eval()
        val_psnr = 0.0
        val_ssim = 0.0
        bicubic_psnr = 0.0
        val_vgg = 0.0
        val_count = 0
        last_sr_np = None

        with torch.no_grad():
            for val_lr, val_hr in val_loader:
                val_lr = val_lr.to(device, non_blocking=True)
                val_hr = val_hr.to(device, non_blocking=True)

                val_fake = netG(val_lr)
                if criterion_vgg is not None:
                    val_vgg += criterion_vgg(val_fake, val_hr).item()

                fake_01 = torch.clamp((val_fake + 1.0) / 2.0, 0.0, 1.0)
                hr_01 = torch.clamp((val_hr + 1.0) / 2.0, 0.0, 1.0)
                lr_01 = torch.clamp((val_lr + 1.0) / 2.0, 0.0, 1.0)

                sr_np = tensor_to_uint8_np(fake_01)
                hr_np = tensor_to_uint8_np(hr_01)
                lr_np = tensor_to_uint8_np(lr_01)
                lh, lw = lr_np.shape[:2]
                bic_np = np.array(
                    Image.fromarray(lr_np).resize((lw * opt.scale_factor, lh * opt.scale_factor), Image.BICUBIC)
                )

                b_p, _ = y_metrics(bic_np, hr_np, border=opt.scale_factor)
                m_p, m_s = y_metrics(sr_np, hr_np, border=opt.scale_factor)

                bicubic_psnr += b_p
                val_psnr += m_p
                val_ssim += m_s
                val_count += 1
                last_sr_np = sr_np

        avg_psnr = val_psnr / val_count
        avg_ssim = val_ssim / val_count
        avg_bicubic = bicubic_psnr / val_count
        avg_vgg = (val_vgg / val_count) if criterion_vgg is not None else 0.0
        gain_psnr = avg_psnr - avg_bicubic
        epoch_d_loss = running_results["d_loss"] / running_results["batch_sizes"]
        epoch_g_loss = running_results["g_loss"] / running_results["batch_sizes"]
        current_lr = schedulerG.get_last_lr()[0]

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "d_loss": epoch_d_loss,
            "g_loss": epoch_g_loss,
            "val_psnr": avg_psnr,
            "bicubic_psnr": avg_bicubic,
            "gain_psnr": gain_psnr,
            "val_ssim": avg_ssim,
            "val_vgg": avg_vgg,
        }
        log_rows.append(row)
        with open(log_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(log_rows)

        d_loss_str = f"Loss_D: {epoch_d_loss:.4f} | " if use_gan else ""
        vgg_str = f" | Val VGG: {avg_vgg:.4f}" if criterion_vgg is not None else ""
        print(
            f"Epoch [{epoch:02d}/{opt.epochs:02d}] | LR: {current_lr:.2e} | {d_loss_str}Loss_G: {epoch_g_loss:.4f} | "
            f"Val PSNR: {avg_psnr:.2f} dB | Bicubic: {avg_bicubic:.2f} dB | "
            f"Gain: {gain_psnr:+.2f} dB | Val SSIM: {avg_ssim:.4f}{vgg_str}"
        )

        if last_sr_np is not None:
            Image.fromarray(last_sr_np).save(os.path.join(opt.epochs_dir, f"epoch_{epoch}_psnr_{avg_psnr:.2f}.png"))

        # Save Model Checkpoints
        torch.save(netG.state_dict(), os.path.join(opt.checkpoint_dir, f"netG_epoch_{epoch}.pth"))
        torch.save(netG.state_dict(), os.path.join(opt.checkpoint_dir, "netG_last.pth"))
        if use_gan and netD is not None:
            torch.save(netD.state_dict(), os.path.join(opt.checkpoint_dir, f"netD_epoch_{epoch}.pth"))
            torch.save(netD.state_dict(), os.path.join(opt.checkpoint_dir, "netD_last.pth"))

        # Best checkpoint is selected by highest validation Y-channel PSNR
        is_best = avg_psnr > best_psnr
        if is_best:
            best_psnr = avg_psnr

        if is_best:
            torch.save(netG.state_dict(), os.path.join(opt.checkpoint_dir, "netG_best.pth"))
            if use_gan and netD is not None:
                torch.save(netD.state_dict(), os.path.join(opt.checkpoint_dir, "netD_best.pth"))
            if opt.export_weights:
                if not use_gan:
                    torch.save(netG.state_dict(), "weights/netG_phase1.pth")
                else:
                    torch.save(netG.state_dict(), "weights/netG_phase2.pth")
                    if netD is not None:
                        torch.save(netD.state_dict(), "weights/netD_phase2.pth")

        schedulerG.step()
        if schedulerD is not None:
            schedulerD.step()


if __name__ == "__main__":
    main()
