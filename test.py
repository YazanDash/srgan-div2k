import argparse
import os
import time

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import ToPILImage, ToTensor

from eval import forward_x8_ensemble
from model import build_generator_from_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Test Single Image with Super-Resolution Generator")
    parser.add_argument("--upscale_factor", default=4, type=int, help="super-resolution upscale factor")
    parser.add_argument("--test_mode", default="GPU", type=str, choices=["GPU", "CPU"], help="use GPU or CPU")
    parser.add_argument("--image_name", type=str, required=True, help="input image path")
    parser.add_argument(
        "--checkpoint",
        "--model_name",
        dest="checkpoint",
        default="weights/netG_phase1.pth",
        type=str,
        help="path to generator checkpoint (.pth)",
    )
    parser.add_argument(
        "--num_res_blocks",
        default=None,
        type=int,
        help="residual blocks (optional; auto-detected from checkpoint)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        type=str,
        help="output folder (defaults to out_srf_<upscale_factor>)",
    )
    parser.add_argument(
        "--no_downsample",
        action="store_true",
        help="treat input image as already low-resolution and upscale it directly by upscale_factor",
    )
    parser.add_argument(
        "--pre_downscale",
        default=1,
        type=int,
        help="optional pre-downscale factor before --no_downsample upscaling (useful for pre-stretched blurry images)",
    )
    parser.add_argument(
        "--self_ensemble",
        action="store_true",
        help="use x8 geometric self-ensemble (test-time augmentation)",
    )
    return parser.parse_args()


def main():
    opt = parse_args()
    s = opt.upscale_factor
    use_cuda = (opt.test_mode == "GPU") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    model = build_generator_from_checkpoint(
        checkpoint_path=opt.checkpoint,
        scale_factor=s,
        num_res_blocks=opt.num_res_blocks,
        device=device,
    )
    model.eval()

    if device.type == "cuda":
        with torch.no_grad():
            _ = model(torch.zeros(1, 3, 64, 64, device=device))
            torch.cuda.synchronize()

    img = Image.open(opt.image_name).convert("RGB")
    w, h = img.size

    output_dir = opt.output_dir or f"out_srf_{s}"
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(opt.image_name))[0]

    hr_image = None
    if opt.no_downsample:
        if opt.pre_downscale > 1:
            p = opt.pre_downscale
            lr_image = img.resize((max(1, w // p), max(1, h // p)), Image.BICUBIC)
        else:
            lr_image = img
        lw, lh = lr_image.size
        target_w, target_h = lw * s, lh * s
    else:
        # Modulo crop rather than distorting aspect ratio with a resize
        w, h = w - (w % s), h - (h % s)
        hr_image = img.crop((0, 0, w, h))
        lr_image = hr_image.resize((w // s, h // s), Image.BICUBIC)
        target_w, target_h = w, h

    bicubic_image = lr_image.resize((target_w, target_h), Image.BICUBIC)
    bicubic_path = os.path.join(output_dir, f"bicubic_{stem}.png")
    lr_path = os.path.join(output_dir, f"lr_{stem}.png")
    bicubic_image.save(bicubic_path)
    lr_image.save(lr_path)

    # Preprocess LR image tensor to [-1, 1]
    image_tensor = (ToTensor()(lr_image).unsqueeze(0) * 2.0 - 1.0).to(device)

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = forward_x8_ensemble(model, image_tensor) if opt.self_ensemble else model(image_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    print(f"Inference time: {elapsed:.4f}s on {device}")

    # Denormalize output from [-1, 1] -> [0, 1] and save lossless PNG
    out = torch.clamp((out + 1.0) / 2.0, 0.0, 1.0)
    out_img = ToPILImage()(out[0].cpu())
    output_filename = os.path.join(output_dir, f"sr_{stem}.png")
    out_img.save(output_filename)

    # Save labeled visual comparison panel
    panels = [
        ("LR (Nearest)", lr_image.resize((target_w, target_h), Image.NEAREST)),
        ("Bicubic", bicubic_image),
        ("SR (Ours)", out_img),
    ]
    if hr_image is not None:
        panels.append(("Original Image", hr_image))

    header_h = 28
    compare = Image.new("RGB", (target_w * len(panels), target_h + header_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(compare)
    for i, (label, panel_img) in enumerate(panels):
        x0 = i * target_w
        compare.paste(panel_img, (x0, header_h))
        draw.text((x0 + 10, 7), label, fill=(240, 240, 240))
    compare_path = os.path.join(output_dir, f"compare_{stem}.png")
    compare.save(compare_path)

    print(f"Saved SR result to {output_filename}")
    print(f"Saved Bicubic baseline to {bicubic_path}")
    print(f"Saved comparison panel to {compare_path}")


if __name__ == "__main__":
    main()
