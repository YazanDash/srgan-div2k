import argparse
import os
from PIL import Image
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Generate downsampled LR validation images from DIV2K HR")
    parser.add_argument("--data_root", type=str, default=".", help="Folder containing DIV2K_valid_HR")
    parser.add_argument("--scale_factor", type=int, default=4, help="Downsampling scale factor")
    return parser.parse_args()


def main():
    opt = parse_args()
    s = opt.scale_factor
    hr_val_dir = os.path.join(opt.data_root, "DIV2K_valid_HR", "DIV2K_valid_HR")
    lr_val_dir = os.path.join(opt.data_root, f"DIV2K_valid_LR_bicubic_X{s}", f"X{s}")
    os.makedirs(lr_val_dir, exist_ok=True)

    hr_files = sorted(f for f in os.listdir(hr_val_dir) if f.endswith(".png"))
    if not hr_files:
        raise FileNotFoundError(f"No PNG images found in {hr_val_dir}")

    print(f"Generating {len(hr_files)} Low-Resolution (x{s}) Validation Images...")
    for filename in tqdm(hr_files):
        hr_path = os.path.join(hr_val_dir, filename)
        base_name = os.path.splitext(filename)[0]
        lr_filename = f"{base_name}x{s}.png"
        lr_path = os.path.join(lr_val_dir, lr_filename)

        img = Image.open(hr_path).convert("RGB")
        w, h = img.size
        w, h = w - (w % s), h - (h % s)
        if (w, h) != img.size:
            img = img.crop((0, 0, w, h))

        lr_img = img.resize((w // s, h // s), Image.BICUBIC)
        lr_img.save(lr_path)

    print(f"Done! Saved {len(hr_files)} LR validation images to '{lr_val_dir}'")


if __name__ == "__main__":
    main()
