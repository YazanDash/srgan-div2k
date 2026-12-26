import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights


class CharbonnierLoss(nn.Module):
    """Smooth L1 / Charbonnier loss: sqrt((x - y)^2 + eps^2)."""
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps2))


class FFTLoss(nn.Module):
    """Frequency-domain L1 loss on 2D real Fast Fourier Transform."""
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
        target_fft = torch.fft.rfft2(target.float(), norm="ortho")
        pred_stack = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_stack = torch.stack([target_fft.real, target_fft.imag], dim=-1)
        return self.criterion(pred_stack, target_stack)


class VGGLoss(nn.Module):
    """
    Perceptual loss: L1 distance between VGG19 feature maps (pre-activation conv5_4,
    features[:35], per ESRGAN best practices) of the generated image and ground-truth image.

    Inputs are expected in [-1, 1]. They are converted to [0, 1] and then ImageNet-normalised
    before being fed to VGG. The VGG weights are frozen.
    """

    def __init__(self, before_activation: bool = True):
        super().__init__()
        end_idx = 35 if before_activation else 36
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features[:end_idx].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.criterion = nn.L1Loss()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def to_imagenet(self, x: torch.Tensor) -> torch.Tensor:
        x_01 = (x + 1.0) / 2.0
        return (x_01 - self.mean) / self.std

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        fake_features = self.vgg(self.to_imagenet(fake))
        with torch.no_grad():
            real_features = self.vgg(self.to_imagenet(real))
        return self.criterion(fake_features, real_features)
