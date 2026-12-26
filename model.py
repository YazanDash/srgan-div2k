import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation / RCAN Channel Attention layer."""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.avg_pool(x))


class ResidualBlock(nn.Module):
    """
    BatchNorm-free Residual Block with optional Channel Attention and Residual Scaling
    (EDSR / RCAN / ESRGAN best practices), plus legacy use_bn support.
    """

    def __init__(
        self,
        channels: int = 64,
        use_bn: bool = False,
        use_ca: bool = True,
        res_scale: float = 0.2,
    ):
        super().__init__()
        self.use_bn = use_bn
        self.res_scale = 1.0 if use_bn else res_scale

        self.conv1 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.prelu = nn.PReLU()

        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.ca = ChannelAttention(channels) if (use_ca and not use_bn) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out)
        return x + out * self.res_scale


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, up_scale: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * (up_scale ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        self.prelu = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.prelu(x)
        return x


# Backwards-compatible alias
UpsampleBLock = UpsampleBlock


class Generator(nn.Module):
    def __init__(
        self,
        scale_factor: int = 4,
        num_res_blocks: int = 12,
        use_bn: bool = False,
        use_ca: bool = True,
        res_scale: float = 0.2,
    ):
        super().__init__()
        is_pow2 = scale_factor > 0 and (scale_factor & (scale_factor - 1)) == 0
        if not (is_pow2 or scale_factor == 3):
            raise ValueError(f"scale_factor must be 3 or a positive power of 2, got {scale_factor}")

        self.scale_factor = scale_factor
        self.num_res_blocks = num_res_blocks
        self.use_bn = use_bn
        self.use_ca = use_ca and not use_bn

        self.head = nn.Sequential(
            nn.Conv2d(3, 64, 9, 1, padding=4),
            nn.PReLU(),
        )

        self.res_blocks = nn.Sequential(
            *[
                ResidualBlock(64, use_bn=use_bn, use_ca=use_ca, res_scale=res_scale)
                for _ in range(num_res_blocks)
            ]
        )

        if use_bn:
            self.mid = nn.Sequential(
                nn.Conv2d(64, 64, 3, 1, padding=1, bias=False),
                nn.BatchNorm2d(64),
            )
        else:
            self.mid = nn.Sequential(
                nn.Conv2d(64, 64, 3, 1, padding=1, bias=True),
            )

        if scale_factor == 3:
            tail: list[nn.Module] = [UpsampleBlock(64, 3)]
        else:
            upsample_block_num = int(round(math.log2(scale_factor)))
            tail = [UpsampleBlock(64, 2) for _ in range(upsample_block_num)]
        tail.append(nn.Conv2d(64, 3, kernel_size=9, padding=4))
        self.tail = nn.Sequential(*tail)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head = self.head(x)
        body = self.mid(self.res_blocks(head))
        out = self.tail(head + body)

        base = F.interpolate(
            x,
            scale_factor=self.scale_factor,
            mode="bicubic",
            align_corners=False,
        )
        sr = base + out
        return torch.clamp(sr, -1.0, 1.0) if not self.training else sr


def build_generator_from_checkpoint(
    checkpoint_path: str,
    scale_factor: int = 4,
    num_res_blocks: int | None = None,
    device: torch.device | str = "cpu",
) -> Generator:
    """
    Inspect a checkpoint state_dict to automatically determine num_res_blocks,
    whether BatchNorm (use_bn) was used, and whether ChannelAttention (use_ca) was used.
    """
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict and not any(
        k.startswith("head.") for k in state_dict
    ):
        state_dict = state_dict["state_dict"]

    keys = list(state_dict.keys())

    res_indices = [
        int(k.split(".")[1])
        for k in keys
        if k.startswith("res_blocks.") and k.split(".")[1].isdigit()
    ]
    inferred_blocks = (max(res_indices) + 1) if res_indices else (num_res_blocks or 12)

    if num_res_blocks is not None and res_indices and num_res_blocks != inferred_blocks:
        warnings.warn(
            f"Requested num_res_blocks={num_res_blocks}, but checkpoint '{checkpoint_path}' "
            f"contains {inferred_blocks} residual blocks; using {inferred_blocks}.",
            stacklevel=2,
        )

    use_bn = any(".bn1." in k or "mid.1.running_mean" in k for k in keys)
    use_ca = any(".ca." in k for k in keys)

    model = Generator(
        scale_factor=scale_factor,
        num_res_blocks=inferred_blocks,
        use_bn=use_bn,
        use_ca=use_ca,
    ).to(device)

    # Handle legacy checkpoints where conv before bn had bias=True
    if use_bn and any(k.endswith("bn1.weight") for k in keys) and any(k.endswith("conv1.bias") for k in keys):
        for block in model.res_blocks:
            block.conv1 = nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=True).to(device)
            block.conv2 = nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=True).to(device)
        model.mid[0] = nn.Conv2d(64, 64, 3, 1, padding=1, bias=True).to(device)

    model.load_state_dict(state_dict)
    return model


class Discriminator(nn.Module):
    def __init__(self, use_spectral_norm: bool = True):
        super().__init__()
        sn = nn.utils.spectral_norm if use_spectral_norm else (lambda m: m)

        self.net = nn.Sequential(
            sn(nn.Conv2d(3, 64, 9, 1, padding=4)),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False)),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            sn(nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1),
            sn(nn.Conv2d(512, 1024, kernel_size=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(1024, 1, kernel_size=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        return self.net(x).view(batch_size)
