<h1 align="center">SRGAN ×4 Single-Image Super-Resolution in PyTorch</h1>

<p align="center">
  <img src="eval_set5/baby_compare.png" alt="Low-resolution input, bicubic, ours, original" width="100%">
  <br>
  <em>Left to right: low-resolution input (enlarged), bicubic interpolation, <b>ours (Phase 1)</b>, original high-resolution image.</em>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c">
  <img alt="License" src="https://img.shields.io/github/license/YazanDash/srgan-div2k">
</p>

A PyTorch implementation of an enhanced **4× single-image super-resolution** network trained on the [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) dataset. Building on SRGAN with modern super-resolution design principles from **EDSR**, **RCAN**, and **ESRGAN**, the generator uses **BatchNorm-free residual blocks with Squeeze-and-Excitation Channel Attention**, residual scaling (`0.2`), sub-pixel (`PixelShuffle`) upsampling, and a global **bicubic skip connection**.

Training follows a two-phase curriculum on a single consumer laptop GPU (NVIDIA RTX 4060, 8 GB VRAM) in **~30 minutes end-to-end**:
1. **Phase 1 (Fidelity Pre-training)**: Charbonnier pixel loss + orthonormal 2D FFT frequency loss (`31.23 dB` on Set5; **`31.31 dB`** with ×8 self-ensemble).
2. **Phase 2 (Perceptual Fine-tuning)**: Pre-activation VGG19 (`conv5_4`) perceptual loss + Relativistic Average GAN (RaGAN) with a spectrally normalized discriminator (`31.18 dB` on Set5).

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Architecture & Method](#architecture--method)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Discussion & Ablation Insights](#discussion--ablation-insights)
- [References](#references)
- [License](#license)

## Highlights

- **Modernized Generator (~1.26M params)**: 12 BatchNorm-free residual blocks with RCAN-style Squeeze-and-Excitation **Channel Attention**, residual scaling (`0.2`), `PixelShuffle` upsampling, and an unconstrained global bicubic residual branch during backpropagation.
- **Frequency + Perceptual + Relativistic Adversarial Objective**:
  - **Phase 1**: Smooth **Charbonnier** pixel loss ($\epsilon = 10^{-3}$) paired with a 2D **Fast Fourier Transform (`rfft2`)** loss (`0.05` weight) to recover high-frequency spectral energy.
  - **Phase 2**: Pre-activation **VGG19 `conv5_4`** feature loss (`features[:35]`) + **Relativistic Average GAN (RaGAN)** against a spectrally normalized discriminator.
- **High-Throughput In-RAM Data Pipeline**: Multi-threaded decoding caches DIV2K `uint8` tensors once in RAM (~7.2 GB for train + val), applying zero-I/O spatially aligned crops, full **dihedral $D_4$** symmetries (flips + 90° transposes), and random **RGB channel permutation** (~23 s/epoch with AMP on an RTX 4060).
- **Standardized Benchmark Evaluation**: Exact 8-bit quantized BT.601 **Y-channel PSNR & SSIM** with a `scale`-pixel border crop (`eval.py` and per-epoch validation in `train.py`), CUDA warmup for accurate latency measurement, and optional **×8 geometric self-ensemble (TTA)**.
- **Auto-Configured Checkpoints & Test Suite**: `build_generator_from_checkpoint()` automatically inspects state dictionaries (`num_res_blocks`, `use_bn`, `use_ca`), retaining backwards compatibility with legacy checkpoints alongside unit tests (`tests/`).

## Results

All metrics are computed by `eval.py` on the BT.601 **Y channel** (range `[16, 235]`) after 8-bit quantization and a 4-pixel border crop on each side, using PIL bicubic downsampling (`×4`).

### Benchmark Summary (×4)

| Benchmark | Bicubic | Legacy Baseline (8-block, BN, L1) | Phase 1 (Charb + FFT) | Phase 2 (RaGAN + VGG) | Phase 1 + ×8 TTA |
| --------- | ------- | --------------------------------- | --------------------- | --------------------- | ---------------- |
| **Set5**  | 28.43 / 0.8230 | 30.16 / 0.8675 | **31.23 / 0.8915** | 31.18 / 0.8902 | **31.31 / 0.8928** |
| **Set14** | 26.09 / 0.7216 | 27.28 / 0.7672 | **28.02 / 0.7846** | 27.99 / 0.7839 | **28.07 / 0.7856** |

*Values reported as `PSNR (dB) / SSIM`. Phase 1 achieves **+2.80 dB** over bicubic (**+2.88 dB** with ×8 TTA) and **+1.07 dB** over the initial 8-block BatchNorm baseline on Set5.*

### Set5 Per-Image Breakdown (×4)

| Image       | Bicubic PSNR / SSIM | Phase 1 PSNR / SSIM | Phase 2 PSNR / SSIM | Phase 1 Gain (dB) |
| ----------- | ------------------- | ------------------- | ------------------- | ----------------- |
| `baby`      | 31.78 / 0.8677      | **33.54 / 0.9018**  | 33.45 / 0.8999      | +1.76             |
| `bird`      | 30.18 / 0.8813      | **33.33 / 0.9345**  | 33.23 / 0.9324      | +3.15             |
| `butterfly` | 22.10 / 0.7525      | **26.65 / 0.8997**  | 26.63 / 0.8990      | +4.55             |
| `head`      | 31.61 / 0.7715      | **32.73 / 0.8088**  | 32.68 / 0.8081      | +1.11             |
| `woman`     | 26.47 / 0.8422      | **29.91 / 0.9130**  | 29.90 / 0.9118      | +3.44             |
| **Average** | **28.43 / 0.8230**  | **31.23 / 0.8915**  | **31.18 / 0.8902**  | **+2.80**         |

Per-image Set14 metrics are tracked in [`eval_set14/results.csv`](eval_set14/results.csv) (Phase 1) and [`eval_set14_phase2/results.csv`](eval_set14_phase2/results.csv) (Phase 2). Mean single-image GPU latency is **~11–18 ms** on an RTX 4060 Laptop GPU.

### Qualitative Comparisons

<p align="center">
  <img src="eval_set5/butterfly_compare.png" alt="Set5 Butterfly comparison" width="100%">
  <br>
  <em>Set5 <code>butterfly</code> (+4.55 dB over bicubic) — Left to right: LR input (nearest), bicubic, <b>ours (Phase 1)</b>, ground-truth HR.</em>
</p>

<p align="center">
  <img src="eval_set14/monarch_compare.png" alt="Set14 Monarch comparison" width="100%">
  <br>
  <em>Set14 <code>monarch</code> (+3.73 dB over bicubic) — Left to right: LR input (nearest), bicubic, <b>ours (Phase 1)</b>, ground-truth HR.</em>
</p>

## Architecture & Method

### Generator (`1,256,770` parameters)

```text
LR image ──► 9×9 Conv + PReLU ──► 12 × [ResidualBlock (No BN + CA, ×0.2)] ──► 3×3 Conv ──┐
                    │                                                                    │ (feature skip)
                    └────────────────────────────────────────────────────────────────────┘
                                                     │
                                  2 × [3×3 Conv ──► PixelShuffle(2) ──► PReLU]   (×4 total)
                                                     │
                                                  9×9 Conv ──► (+) Bicubic ×4 of LR ──► SR image
```

- **Residual Block**: `Conv3×3 → PReLU → Conv3×3 → ChannelAttention(r=16)` scaled by `res_scale = 0.2` before the identity skip connection. Batch Normalization is omitted to preserve contrast/scale fidelity and save ~40% activation memory (Lim et al., 2017).
- **Unclamped Training Gradients**: Output clamping to `[-1, 1]` is applied only in `.eval()` mode so overshooting edge pixels never suffer zeroed gradients during backpropagation.
- **Multi-Scale Support**: Supports `×2`, `×3`, `×4`, and `×8` scaling factors, plus legacy `--use_bn` / `--no_ca` flags.

### Discriminator (`5,227,393` parameters)

A VGG-style classifier (`9×9` stem + seven `3×3` convolutions with strided downsampling from `64` to `512` channels + global average pooling + `1×1` head) stabilized with **Spectral Normalization** on every convolutional layer and trained with **Relativistic Average GAN (RaGAN)** loss. During the generator update step, discriminator parameters and BatchNorm running-statistic updates are frozen via `freeze_discriminator_for_g`.

### Two-Phase Training Recipe

| Phase | Objective | Crop (HR) | Batch | Epochs | Optimiser & Schedule | Time (RTX 4060) |
| ----- | --------- | --------- | ----- | ------ | -------------------- | --------------- |
| **1. Pre-training** | $\mathcal{L}_{\text{Charb}} + 0.05\,\mathcal{L}_{\text{FFT}}$ | `160×160` | 64 | 40 | AdamW (`lr=3e-4`, cosine $\to 10^{-6}$), AMP, grad clip `1.0` | ~16 min |
| **2. Perceptual GAN** | $\mathcal{L}_{\text{Charb}} + 0.05\,\mathcal{L}_{\text{FFT}} + 0.006\,\mathcal{L}_{\text{VGG}} + 10^{-3}\,\mathcal{L}_{\text{RaGAN}}$ | `128×128` | 16 | 15 | AdamW (`lr=1e-5` on G & D, cosine $\to 10^{-6}$), AMP | ~15 min |

- **Augmentations**: Full dihedral group $D_4$ (random horizontal flip, vertical flip, 90° transpose) in both phases, plus 50% random **RGB channel permutation** in Phase 1.
- **Aligned Validation**: Deterministic center crop computed in LR coordinates first (`x_hr = x_lr * scale`) to prevent sub-grid spatial phase shifts on odd-dimensioned images.

## Project Structure

```text
srgan-div2k/
├── model.py                 Generator (BN-free + Channel Attention), Discriminator (SN), checkpoint auto-loader
├── load.py                  Threaded in-RAM DIV2K datasets with aligned crops & D4 / RGB augmentations
├── loss.py                  Charbonnier, orthonormal 2D FFT, and pre-activation VGG19 (conv5_4) losses
├── train.py                 AMP two-phase training loop, RaGAN updates, Y-channel validation & CSV logging
├── eval.py                  Benchmark evaluator (Y-channel PSNR / SSIM vs. bicubic, ×8 self-ensemble)
├── test.py                  Single-image super-resolution (benchmark degradation or direct --no_downsample)
├── gen_val_lr_images.py     Utility to generate ×N bicubic LR validation images from DIV2K HR
├── tests/                   Unit & integration test suite (pytest / unittest)
├── weights/                 Pre-trained Phase 1 & Phase 2 generator weights
├── Set5/ & Set14/           Standard super-resolution benchmark images
├── eval_set5*/              Phase 1 & Phase 2 Set5 visual panels and results.csv
├── eval_set14*/             Phase 1 & Phase 2 Set14 visual panels and results.csv
├── requirements.txt         Python dependencies (UTF-8)
└── LICENSE                  MIT License
```

## Getting Started

```bash
git clone https://github.com/YazanDash/srgan-div2k.git
cd srgan-div2k

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

pip install -r requirements.txt
```

> **Note on CUDA**: Install the CUDA-enabled build of `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) matching your driver if `pip` defaults to a CPU wheel. Phase 2 automatically downloads pretrained `VGG19` weights (~548 MB) on first run.

### Dataset Setup (For Training Only)

Pre-trained weights and `Set5` / `Set14` are included out of the box for evaluation and inference. To train from scratch, download the [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) HR and `×4` bicubic LR splits and place (or symlink) them under `<data_root>`:

```text
<data_root>/
├── DIV2K_train_HR/DIV2K_train_HR/            *.png
├── DIV2K_train_LR_bicubic_X4/X4/             *.png
├── DIV2K_valid_HR/DIV2K_valid_HR/            *.png
└── DIV2K_valid_LR_bicubic_X4/X4/             *.png
```

If you only downloaded `DIV2K_valid_HR`, generate the validation LR split via:

```bash
python gen_val_lr_images.py --data_root . --scale_factor 4
```

Caching the full DIV2K training and validation splits in RAM uses **~7.2 GB** of system memory (pass `--no_cache` on lower-memory machines).

## Usage

```mermaid
flowchart LR
    A["Install requirements"] --> B["Download DIV2K"]
    B --> C["Phase 1: Charbonnier + FFT"]
    C --> D{"Perceptual fine-tuning?"}
    D -- "optional" --> E["Phase 2: + Pre-act VGG19 + RaGAN"]
    C --> F["Evaluate (eval.py / --self_ensemble)"]
    E --> F
    F --> G["Single-Image Inference (test.py)"]
```

### 1. Evaluate Pre-trained Models

Residual block count and architectural flags are inferred automatically from each checkpoint:

```bash
# Phase 1 (highest PSNR / SSIM)
python eval.py --data_dir Set5  --checkpoint weights/netG_phase1.pth --output_dir eval_set5
python eval.py --data_dir Set14 --checkpoint weights/netG_phase1.pth --output_dir eval_set14

# Phase 2 (adversarial + perceptual fine-tuned)
python eval.py --data_dir Set5  --checkpoint weights/netG_phase2.pth --output_dir eval_set5_phase2
python eval.py --data_dir Set14 --checkpoint weights/netG_phase2.pth --output_dir eval_set14_phase2

# Phase 1 with ×8 geometric self-ensemble (test-time augmentation)
python eval.py --data_dir Set5  --checkpoint weights/netG_phase1.pth --self_ensemble --no_save_images
```

### 2. Super-Resolve a Single Image

```bash
# Benchmark mode: downsamples HR image 4× first and saves LR, Bicubic, SR, and comparison panel
python test.py --image_name Set5/butterfly.png --checkpoint weights/netG_phase1.pth

# Real-world mode: directly upscales an existing low-resolution image by 4× without downsampling
python test.py --image_name path/to/low_res.png --checkpoint weights/netG_phase2.pth --no_downsample
```

Outputs (`sr_<name>.png`, `bicubic_<name>.png`, `lr_<name>.png`, and `compare_<name>.png`) are saved to `out_srf_4/` (configurable via `--output_dir`).

### 3. Python API

```python
import torch
from model import build_generator_from_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_generator_from_checkpoint("weights/netG_phase1.pth", scale_factor=4, device=device)
model.eval()

# x: LR RGB tensor of shape [B, 3, H, W] normalized to [-1, 1]
with torch.no_grad():
    sr = model(x)  # [B, 3, 4H, 4W] clamped to [-1, 1]
```

### 4. Train from Scratch

**Phase 1 — Pixel & Frequency Pre-training:**

```bash
python train.py --data_root . \
    --num_res_blocks 12 --train_crop_size 160 --batch_size 64 --epochs 40 \
    --lr 3e-4 --fft_weight 0.05 --gan_weight 0.0 --vgg_weight 0.0 --num_workers 0
```

**Phase 2 — Perceptual & RaGAN Fine-tuning:**

```bash
python train.py --data_root . \
    --load_checkpoint checkpoints/netG_best.pth --checkpoint_dir checkpoints_phase2 \
    --num_res_blocks 12 --train_crop_size 128 --batch_size 16 --epochs 15 \
    --lr 1e-5 --gan_weight 1e-3 --vgg_weight 0.006 --fft_weight 0.05 --num_workers 0
```

Each epoch logs learning rate, generator/discriminator losses, validation Y-channel PSNR, bicubic PSNR, gain, and SSIM both to stdout and `<checkpoint_dir>/train_log.csv`, saves `<checkpoint_dir>/netG_best.pth`, and writes visual previews to `epochs/`. Pass `--export_weights` to also export the best weights directly into `weights/`.

#### `train.py` CLI Reference

| Argument | Default | Description |
| -------- | ------- | ----------- |
| `--data_root` | `.` | Root directory containing `DIV2K_*` folders |
| `--scale_factor` | `4` | Upscale factor (`2`, `3`, `4`, or `8`) |
| `--num_res_blocks` | `12` | Number of residual blocks in `Generator` |
| `--train_crop_size` | `160` | Training HR patch size (must be divisible by `scale_factor`) |
| `--val_crop_size` | `256` | Validation HR center-crop size |
| `--batch_size` | `32` | Training mini-batch size |
| `--epochs` | `40` | Number of training epochs |
| `--lr` | `3e-4` | Initial learning rate for AdamW |
| `--fft_weight` | `0.05` | Frequency-domain `rfft2` L1 loss weight (`0.0` disables) |
| `--gan_weight` | `0.0` | RaGAN adversarial loss weight (`0.0` disables Discriminator) |
| `--vgg_weight` | `0.0` | Pre-activation VGG19 perceptual loss weight (`0.0` disables) |
| `--num_workers` | `0` | DataLoader workers (`0` avoids IPC overhead when cached in RAM) |
| `--no_cache` | `False` | Stream images from disk instead of caching in RAM |
| `--no_amp` | `False` | Disable CUDA Automatic Mixed Precision |
| `--use_bn` / `--no_ca` | `False` | Legacy architecture toggles (enable BatchNorm / disable Channel Attention) |
| `--seed` | `42` | Random seed across Python, NumPy, and PyTorch |
| `--load_checkpoint` | `""` | Pre-trained Generator `.pth` to initialize from |
| `--load_d_checkpoint` | `""` | Pre-trained Discriminator `.pth` to initialize from |
| `--checkpoint_dir` | `checkpoints` | Output directory for per-epoch checkpoints, `netG_best.pth`, and `train_log.csv` |
| `--export_weights` | `False` | Also export best weights to `weights/netG_phase{1,2}.pth` |

### 5. Run Tests

```bash
pytest -q
```

## Discussion & Ablation Insights

Starting from an initial 8-block BatchNorm + L1 baseline (`30.16 dB` on Set5, ~50 minutes of I/O-bound training), systematic architectural and data-pipeline upgrades yielded **+1.07 dB** (+1.15 dB with ×8 TTA) while **cutting Phase 1 training time to ~16 minutes**:

1. **Removing BatchNorm + Adding Channel Attention & Residual Scaling**: Eliminating `BatchNorm2d` from the generator prevented patch-level contrast normalization artifacts and freed ~40% VRAM, enabling a deeper 12-block backbone with `160×160` HR patches on an 8 GB GPU.
2. **Eliminating Training-Time Output Clamping & Validation Misalignment**: Removing `torch.clamp(-1, 1)` during training restored gradient flow on high-contrast edges, while computing validation center crops in LR pixel coordinates eliminated a 2-pixel spatial phase shift on odd-sized validation images.
3. **Charbonnier + 2D FFT Spectral Supervision**: Pairing smooth Charbonnier loss with orthonormal `rfft2` supervision explicitly penalized high-frequency roll-off (driving Set5 `butterfly` from `24.07 dB` to `26.65 dB`).
4. **Conservative RaGAN + Pre-Activation VGG19 Fine-Tuning**: Using pre-activation `conv5_4` features and spectral-normalized RaGAN kept the Phase 2 perceptual-distortion PSNR trade-off within `0.05 dB` of Phase 1 (`31.18 dB` vs. `31.23 dB`). Note that published benchmarks often use MATLAB `imresize` bicubic degradation rather than PIL bicubic, so cross-paper comparisons should account for degradation-kernel differences.

## References

1. C. Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network* (SRGAN), CVPR 2017. [arXiv:1609.04802](https://arxiv.org/abs/1609.04802)
2. B. Lim et al., *Enhanced Deep Residual Networks for Single Image Super-Resolution* (EDSR), CVPR Workshops 2017. [arXiv:1707.02921](https://arxiv.org/abs/1707.02921)
3. Y. Zhang et al., *Image Super-Resolution Using Very Deep Residual Channel Attention Networks* (RCAN), ECCV 2018. [arXiv:1807.02758](https://arxiv.org/abs/1807.02758)
4. X. Wang et al., *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*, ECCV Workshops 2018. [arXiv:1809.00219](https://arxiv.org/abs/1809.00219)
5. S.-J. Cho et al., *Rethinking Coarse-to-Fine Approach in Single Image Deblurring* (Multi-scale FFT frequency loss), ICCV 2021. [arXiv:2108.05054](https://arxiv.org/abs/2108.05054)
6. E. Agustsson and R. Timofte, *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study* (DIV2K), CVPR Workshops 2017. [Dataset page](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
7. M. Bevilacqua et al., *Low-Complexity Single-Image Super-Resolution Based on Nonnegative Neighbor Embedding* (Set5), BMVC 2012.
8. R. Zeyde et al., *On Single Image Scale-Up Using Sparse-Representations* (Set14), Curves and Surfaces 2010.

## License

Released under the [MIT License](LICENSE).

Author: [YazanDash](https://github.com/YazanDash)
