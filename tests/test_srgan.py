import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from eval import forward_x8_ensemble, rgb_to_y, y_metrics  # noqa: E402
from load import DIV2KDataset, DIV2KValDataset  # noqa: E402
from loss import CharbonnierLoss, FFTLoss  # noqa: E402
from model import (  # noqa: E402
    Discriminator,
    Generator,
    build_generator_from_checkpoint,
)
from train import freeze_discriminator_for_g  # noqa: E402


def _create_synthetic_div2k(root: Path, scale: int = 4, num_train: int = 3, num_val: int = 2) -> None:
    """Create tiny spatially aligned HR/LR image pairs (including odd LR dimensions and 'x' in stems)."""
    rng = np.random.default_rng(123)
    splits = [
        ("train", num_train, ["0001", "fox_texture_02", "box_03"]),
        ("valid", num_val, ["0801", "matrix_0802"]),
    ]
    for split, count, names in splits:
        hr_dir = root / f"DIV2K_{split}_HR" / f"DIV2K_{split}_HR"
        lr_dir = root / f"DIV2K_{split}_LR_bicubic_X{scale}" / f"X{scale}"
        hr_dir.mkdir(parents=True, exist_ok=True)
        lr_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            stem = names[i]
            # Use odd LR height (e.g. 45) so naive independent center crops would misalign by 2 px
            w_lr, h_lr = 48, 45
            w_hr, h_hr = w_lr * scale, h_lr * scale
            arr = rng.integers(0, 256, size=(h_hr, w_hr, 3), dtype=np.uint8)
            hr_img = Image.fromarray(arr, mode="RGB")
            lr_img = hr_img.resize((w_lr, h_lr), Image.BICUBIC)
            hr_img.save(hr_dir / f"{stem}.png")
            lr_img.save(lr_dir / f"{stem}x{scale}.png")


class TestModelAndCheckpoints(unittest.TestCase):
    def test_generator_scales_and_clamping_behavior(self):
        for scale in (2, 3, 4, 8):
            gen = Generator(scale_factor=scale, num_res_blocks=2)
            x = torch.randn(2, 3, 16, 16, requires_grad=True)

            # Training mode: output is unclamped and gradients flow even on extreme inputs
            gen.train()
            out_train = gen(x * 5.0)
            self.assertEqual(out_train.shape, (2, 3, 16 * scale, 16 * scale))
            out_train.mean().backward()
            self.assertIsNotNone(x.grad)
            self.assertGreater(x.grad.abs().sum().item(), 0.0)
            x.grad = None

            # Eval mode: output is strictly bounded to [-1, 1]
            gen.eval()
            with torch.no_grad():
                out_eval = gen(x * 5.0)
            self.assertLessEqual(out_eval.max().item(), 1.0)
            self.assertGreaterEqual(out_eval.min().item(), -1.0)

    def test_invalid_scale_factor_raises(self):
        for bad_scale in (0, -4, 5, 6, 7):
            with self.assertRaises(ValueError):
                Generator(scale_factor=bad_scale, num_res_blocks=2)

    def test_checkpoint_autodetection_synthetic_and_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. BN-free + Channel Attention checkpoint
            g_modern = Generator(scale_factor=4, num_res_blocks=6, use_bn=False, use_ca=True)
            modern_path = os.path.join(tmp, "modern.pth")
            torch.save(g_modern.state_dict(), modern_path)

            loaded_modern = build_generator_from_checkpoint(modern_path, device="cpu")
            self.assertEqual(len(loaded_modern.res_blocks), 6)
            self.assertFalse(loaded_modern.use_bn)
            self.assertTrue(loaded_modern.use_ca)

            # 2. Legacy BN checkpoint
            g_legacy = Generator(scale_factor=4, num_res_blocks=4, use_bn=True, use_ca=False)
            legacy_path = os.path.join(tmp, "legacy.pth")
            torch.save(g_legacy.state_dict(), legacy_path)

            loaded_legacy = build_generator_from_checkpoint(legacy_path, device="cpu")
            self.assertEqual(len(loaded_legacy.res_blocks), 4)
            self.assertTrue(loaded_legacy.use_bn)

        # 3. Released checkpoints on disk (if present)
        for fname, expected_blocks, expected_bn in [
            ("netG_phase1.pth", 12, False),
            ("netG_phase2.pth", 12, False),
            ("netG_phase1_legacy.pth", 8, True),
        ]:
            ckpt = REPO_DIR / "weights" / fname
            if ckpt.is_file():
                m = build_generator_from_checkpoint(str(ckpt), device="cpu")
                self.assertEqual(len(m.res_blocks), expected_blocks)
                self.assertEqual(m.use_bn, expected_bn)

    def test_discriminator_and_freeze_context(self):
        netD = Discriminator(use_spectral_norm=True)
        netD.train()
        x = torch.randn(4, 3, 64, 64)
        logits = netD(x)
        self.assertEqual(logits.shape, (4,))

        bn_layers = [m for m in netD.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        before_means = [m.running_mean.clone() for m in bn_layers]

        with freeze_discriminator_for_g(netD):
            self.assertTrue(all(not p.requires_grad for p in netD.parameters()))
            _ = netD(torch.randn(4, 3, 64, 64) * 3.0 + 2.0)

        # BatchNorm running statistics must remain untouched during generator freeze
        for m, prev in zip(bn_layers, before_means):
            self.assertTrue(torch.allclose(m.running_mean, prev))
        self.assertTrue(all(p.requires_grad for p in netD.parameters()))


class TestDataPipelineLossesAndMetrics(unittest.TestCase):
    def test_dataset_matching_alignment_and_caching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_div2k(root, scale=4)

            train_hr = str(root / "DIV2K_train_HR" / "DIV2K_train_HR")
            train_lr = str(root / "DIV2K_train_LR_bicubic_X4" / "X4")
            val_hr = str(root / "DIV2K_valid_HR" / "DIV2K_valid_HR")
            val_lr = str(root / "DIV2K_valid_LR_bicubic_X4" / "X4")

            ds = DIV2KDataset(train_hr, train_lr, hr_crop_size=64, scale_factor=4, cache_in_ram=True, repeat=2)
            self.assertEqual(len(ds.hr_paths), 3)  # Includes stems containing 'x' like fox_texture_02
            self.assertEqual(len(ds), 6)
            lr_t, hr_t = ds[0]
            self.assertEqual(lr_t.shape, (3, 16, 16))
            self.assertEqual(hr_t.shape, (3, 64, 64))
            self.assertTrue(lr_t.is_contiguous())
            self.assertTrue(hr_t.is_contiguous())

            # Verify exact spatial alignment on odd LR height (h_lr = 45, lr_crop = 32 -> y_lr = 6 -> y_hr = 24)
            val_ds = DIV2KValDataset(val_hr, val_lr, hr_crop_size=128, scale_factor=4, cache_in_ram=False)
            val_lr_t, val_hr_t = val_ds[0]
            self.assertEqual(val_lr_t.shape, (3, 32, 32))
            self.assertEqual(val_hr_t.shape, (3, 128, 128))

            raw_hr = np.array(Image.open(val_ds.hr_paths[0]).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            # Expected top-left: x_lr = (48 - 32) // 2 = 8 -> x_hr = 32; y_lr = (45 - 32) // 2 = 6 -> y_hr = 24
            expected_hr_crop = torch.from_numpy(raw_hr[24 : 24 + 128, 32 : 32 + 128]).permute(2, 0, 1)
            self.assertTrue(torch.allclose(val_hr_t, expected_hr_crop, atol=1e-5))

    def test_losses_and_y_metrics(self):
        pred = torch.randn(2, 3, 32, 32, requires_grad=True)
        target = torch.randn(2, 3, 32, 32)

        loss = CharbonnierLoss()(pred, target) + 0.05 * FFTLoss()(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertAlmostEqual(CharbonnierLoss(eps=1e-3)(target, target).item(), 1e-3, places=6)
        self.assertAlmostEqual(FFTLoss()(target, target).item(), 0.0, places=6)

        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        y = rgb_to_y(img)
        self.assertEqual(y.shape, (32, 32))
        psnr, ssim = y_metrics(img, img, border=4)
        self.assertGreater(psnr, 90.0)
        self.assertAlmostEqual(ssim, 1.0, places=5)

    def test_self_ensemble_output_shape(self):
        gen = Generator(scale_factor=4, num_res_blocks=1).eval()
        x = torch.randn(1, 3, 12, 16)
        with torch.no_grad():
            sr = forward_x8_ensemble(gen, x)
        self.assertEqual(sr.shape, (1, 3, 48, 64))


class TestCLISmoke(unittest.TestCase):
    def test_train_eval_and_test_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_div2k(root, scale=4, num_train=2, num_val=2)
            ckpt_dir = root / "ckpts"
            epochs_dir = root / "epochs"
            eval_dir = root / "eval_out"
            single_dir = root / "single_out"

            # 1. Smoke-test Phase 1 training (1 epoch)
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "train.py"),
                    "--data_root",
                    str(root),
                    "--num_res_blocks",
                    "2",
                    "--train_crop_size",
                    "64",
                    "--val_crop_size",
                    "128",
                    "--batch_size",
                    "4",
                    "--epochs",
                    "1",
                    "--num_workers",
                    "0",
                    "--checkpoint_dir",
                    str(ckpt_dir),
                    "--epochs_dir",
                    str(epochs_dir),
                ],
                check=True,
                cwd=str(REPO_DIR),
            )

            best_ckpt = ckpt_dir / "netG_best.pth"
            log_csv = ckpt_dir / "train_log.csv"
            self.assertTrue(best_ckpt.is_file())
            self.assertTrue(log_csv.is_file())
            with open(log_csv, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertIn("val_psnr", rows[0])

            # 1b. Smoke-test Phase 2 RaGAN fine-tuning (without VGG download)
            ckpt_p2_dir = root / "ckpts_p2"
            res_p2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "train.py"),
                    "--data_root",
                    str(root),
                    "--load_checkpoint",
                    str(best_ckpt),
                    "--num_res_blocks",
                    "2",
                    "--train_crop_size",
                    "64",
                    "--val_crop_size",
                    "128",
                    "--batch_size",
                    "4",
                    "--epochs",
                    "1",
                    "--gan_weight",
                    "1e-3",
                    "--vgg_weight",
                    "0.0",
                    "--num_workers",
                    "0",
                    "--checkpoint_dir",
                    str(ckpt_p2_dir),
                    "--epochs_dir",
                    str(epochs_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=str(REPO_DIR),
            )
            self.assertIn("Loss_D:", res_p2.stdout)
            self.assertTrue((ckpt_p2_dir / "netD_best.pth").is_file())

            # 2. Smoke-test eval.py on validation HR folder
            val_hr_folder = root / "DIV2K_valid_HR" / "DIV2K_valid_HR"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "eval.py"),
                    "--data_dir",
                    str(val_hr_folder),
                    "--checkpoint",
                    str(best_ckpt),
                    "--output_dir",
                    str(eval_dir),
                    "--cpu",
                ],
                check=True,
                cwd=str(REPO_DIR),
            )
            self.assertTrue((eval_dir / "results.csv").is_file())

            # 3. Smoke-test test.py (--no_downsample)
            sample_img = next(val_hr_folder.glob("*.png"))
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_DIR / "test.py"),
                    "--image_name",
                    str(sample_img),
                    "--checkpoint",
                    str(best_ckpt),
                    "--output_dir",
                    str(single_dir),
                    "--test_mode",
                    "CPU",
                    "--no_downsample",
                ],
                check=True,
                cwd=str(REPO_DIR),
            )
            self.assertTrue((single_dir / f"sr_{sample_img.stem}.png").is_file())
            self.assertTrue((single_dir / f"compare_{sample_img.stem}.png").is_file())


if __name__ == "__main__":
    unittest.main()
