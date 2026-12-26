import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def _list_images(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Image directory does not exist: {folder}")
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(EXTS)
    )


def _match_hr_lr_pairs(hr_dir: str, lr_dir: str, scale_factor: int = 4) -> tuple[list[str], list[str]]:
    hr_files = _list_images(hr_dir)
    lr_files = _list_images(lr_dir)

    if not hr_files or not lr_files:
        raise ValueError(f"No images found in directories:\nHR: {hr_dir}\nLR: {lr_dir}")

    suffix = f"x{scale_factor}"
    lr_dict = {}
    for p in lr_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        base_id = stem[: -len(suffix)] if stem.endswith(suffix) else stem
        lr_dict[base_id] = p

    hr_paths, lr_paths = [], []
    for hr_p in hr_files:
        base_id = os.path.splitext(os.path.basename(hr_p))[0]
        if base_id in lr_dict:
            hr_paths.append(hr_p)
            lr_paths.append(lr_dict[base_id])

    if not hr_paths:
        raise ValueError(f"No matching HR/LR file pairs found for scale x{scale_factor}!")
    return hr_paths, lr_paths


def _decode_image_pair(pair: tuple[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
    hr_path, lr_path = pair
    hr_arr = np.array(Image.open(hr_path).convert("RGB"), dtype=np.uint8)
    lr_arr = np.array(Image.open(lr_path).convert("RGB"), dtype=np.uint8)
    hr_t = torch.from_numpy(hr_arr).permute(2, 0, 1).contiguous()
    lr_t = torch.from_numpy(lr_arr).permute(2, 0, 1).contiguous()
    return hr_t, lr_t


class DIV2KDataset(Dataset):
    """
    Dataset loader for paired High-Resolution (HR) and Low-Resolution (LR) images.
    Decodes and caches uint8 tensors in RAM once during initialization, and applies
    synchronized random cropping, full D4 dihedral geometric augmentations, and
    optional RGB channel permutation.
    """

    def __init__(
        self,
        hr_dir: str,
        lr_dir: str,
        hr_crop_size: int = 128,
        scale_factor: int = 4,
        cache_in_ram: bool = True,
        rgb_shuffle: bool = True,
        repeat: int = 10,
    ):
        super().__init__()
        if hr_crop_size <= 0 or hr_crop_size % scale_factor != 0:
            raise ValueError(
                f"hr_crop_size ({hr_crop_size}) must be positive and divisible by scale_factor ({scale_factor})"
            )

        self.hr_crop_size = hr_crop_size
        self.scale_factor = scale_factor
        self.lr_crop_size = hr_crop_size // scale_factor
        self.cache_in_ram = cache_in_ram
        self.rgb_shuffle = rgb_shuffle
        self.repeat = repeat

        self.hr_paths, self.lr_paths = _match_hr_lr_pairs(hr_dir, lr_dir, scale_factor)

        self.hr_cache: list[torch.Tensor] = []
        self.lr_cache: list[torch.Tensor] = []

        if self.cache_in_ram:
            pairs = list(zip(self.hr_paths, self.lr_paths))
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
                for hr_t, lr_t in tqdm(
                    ex.map(_decode_image_pair, pairs),
                    total=len(pairs),
                    desc="Caching DIV2K Train in RAM",
                    leave=False,
                ):
                    self.hr_cache.append(hr_t)
                    self.lr_cache.append(lr_t)

    def __len__(self) -> int:
        return len(self.hr_paths) * self.repeat

    def _sync_transform_tensors(
        self, hr_t: torch.Tensor, lr_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, h_lr, w_lr = lr_t.shape
        _, h_hr, w_hr = hr_t.shape

        if w_lr < self.lr_crop_size or h_lr < self.lr_crop_size:
            raise ValueError(
                f"LR image size ({w_lr}x{h_lr}) is smaller than requested LR crop size ({self.lr_crop_size})."
            )
        if w_hr < self.hr_crop_size or h_hr < self.hr_crop_size:
            raise ValueError(
                f"HR image size ({w_hr}x{h_hr}) is smaller than requested HR crop size ({self.hr_crop_size})."
            )

        # 1. Synchronized Random Crop (computed in LR grid and scaled to HR)
        max_x_lr = min(w_lr - self.lr_crop_size, (w_hr - self.hr_crop_size) // self.scale_factor)
        max_y_lr = min(h_lr - self.lr_crop_size, (h_hr - self.hr_crop_size) // self.scale_factor)
        x_lr = random.randint(0, max_x_lr)
        y_lr = random.randint(0, max_y_lr)

        x_hr = x_lr * self.scale_factor
        y_hr = y_lr * self.scale_factor

        lr_crop = lr_t[:, y_lr : y_lr + self.lr_crop_size, x_lr : x_lr + self.lr_crop_size]
        hr_crop = hr_t[:, y_hr : y_hr + self.hr_crop_size, x_hr : x_hr + self.hr_crop_size]

        # 2. Full Dihedral D4 Augmentation (Horizontal Flip, Vertical Flip, 90-degree Transpose)
        if random.random() < 0.5:
            lr_crop = torch.flip(lr_crop, dims=[2])
            hr_crop = torch.flip(hr_crop, dims=[2])

        if random.random() < 0.5:
            lr_crop = torch.flip(lr_crop, dims=[1])
            hr_crop = torch.flip(hr_crop, dims=[1])

        if random.random() < 0.5:
            lr_crop = lr_crop.transpose(1, 2)
            hr_crop = hr_crop.transpose(1, 2)

        # 3. Random RGB Channel Permutation (50% probability when enabled)
        if self.rgb_shuffle and random.random() < 0.5:
            perm = torch.randperm(3)
            lr_crop = lr_crop[perm]
            hr_crop = hr_crop[perm]

        # 4. Normalize from uint8 [0, 255] -> contiguous float32 [-1.0, 1.0]
        lr_tensor = lr_crop.contiguous().float().div_(127.5).sub_(1.0)
        hr_tensor = hr_crop.contiguous().float().div_(127.5).sub_(1.0)

        return lr_tensor, hr_tensor

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = idx % len(self.hr_paths)

        if self.cache_in_ram:
            hr_t = self.hr_cache[idx]
            lr_t = self.lr_cache[idx]
        else:
            hr_t, lr_t = _decode_image_pair((self.hr_paths[idx], self.lr_paths[idx]))

        return self._sync_transform_tensors(hr_t, lr_t)


class DIV2KValDataset(Dataset):
    """
    Validation Dataset: Spatially-aligned deterministic center crop with RAM caching.
    """

    def __init__(
        self,
        hr_dir: str,
        lr_dir: str,
        hr_crop_size: int = 256,
        scale_factor: int = 4,
        cache_in_ram: bool = True,
    ):
        super().__init__()
        if hr_crop_size <= 0 or hr_crop_size % scale_factor != 0:
            raise ValueError(
                f"hr_crop_size ({hr_crop_size}) must be positive and divisible by scale_factor ({scale_factor})"
            )

        self.hr_crop_size = hr_crop_size
        self.scale_factor = scale_factor
        self.lr_crop_size = hr_crop_size // scale_factor
        self.cache_in_ram = cache_in_ram

        self.hr_paths, self.lr_paths = _match_hr_lr_pairs(hr_dir, lr_dir, scale_factor)

        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.cache_in_ram:
            pairs = list(zip(self.hr_paths, self.lr_paths))
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
                for hr_t, lr_t in tqdm(
                    ex.map(_decode_image_pair, pairs),
                    total=len(pairs),
                    desc="Caching DIV2K Val in RAM",
                    leave=False,
                ):
                    self.samples.append(self._aligned_center_crop(hr_t, lr_t))

    def _aligned_center_crop(
        self, hr_t: torch.Tensor, lr_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, h_lr, w_lr = lr_t.shape
        _, h_hr, w_hr = hr_t.shape

        if w_lr < self.lr_crop_size or h_lr < self.lr_crop_size:
            raise ValueError(
                f"Validation LR image size ({w_lr}x{h_lr}) is smaller than LR crop size ({self.lr_crop_size})."
            )
        if w_hr < self.hr_crop_size or h_hr < self.hr_crop_size:
            raise ValueError(
                f"Validation HR image size ({w_hr}x{h_hr}) is smaller than HR crop size ({self.hr_crop_size})."
            )

        x_lr = (w_lr - self.lr_crop_size) // 2
        y_lr = (h_lr - self.lr_crop_size) // 2
        x_hr = x_lr * self.scale_factor
        y_hr = y_lr * self.scale_factor

        lr_crop = lr_t[:, y_lr : y_lr + self.lr_crop_size, x_lr : x_lr + self.lr_crop_size].contiguous()
        hr_crop = hr_t[:, y_hr : y_hr + self.hr_crop_size, x_hr : x_hr + self.hr_crop_size].contiguous()
        return lr_crop, hr_crop

    def __len__(self) -> int:
        return len(self.hr_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cache_in_ram:
            lr_crop, hr_crop = self.samples[idx]
        else:
            hr_t, lr_t = _decode_image_pair((self.hr_paths[idx], self.lr_paths[idx]))
            lr_crop, hr_crop = self._aligned_center_crop(hr_t, lr_t)

        lr_tensor = lr_crop.float().div(127.5).sub(1.0)
        hr_tensor = hr_crop.float().div(127.5).sub(1.0)
        return lr_tensor, hr_tensor


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    HR_DIR = "DIV2K_train_HR/DIV2K_train_HR"
    LR_DIR = "DIV2K_train_LR_bicubic_X4/X4"

    dataset = DIV2KDataset(
        hr_dir=HR_DIR,
        lr_dir=LR_DIR,
        hr_crop_size=128,
        scale_factor=4,
    )

    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

    for lr_batch, hr_batch in dataloader:
        print(f"Matched Image Pairs : {len(dataset)}")
        print(f"LR Batch Shape      : {lr_batch.shape}")  # Expected: [16, 3, 32, 32]
        print(f"HR Batch Shape      : {hr_batch.shape}")  # Expected: [16, 3, 128, 128]
        print(f"LR Value Range      : [{lr_batch.min():.2f}, {lr_batch.max():.2f}]")
        print(f"HR Value Range      : [{hr_batch.min():.2f}, {hr_batch.max():.2f}]")
        break
