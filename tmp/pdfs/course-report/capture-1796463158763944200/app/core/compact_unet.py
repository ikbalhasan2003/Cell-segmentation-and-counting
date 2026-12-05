"""Compact foreground U-Net architecture and grayscale inference."""
from pathlib import Path
from pickle import UnpicklingError

import cv2
import numpy as np
import torch
from torch import nn

INPUT_SIZE = 96


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels),
        nn.ReLU(), nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels), nn.ReLU(),
    )


class CompactUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = block(1, 8)
        self.down = block(8, 16)
        self.bottleneck = block(16, 24)
        self.up = block(40, 16)
        self.decoder = block(24, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, image):
        full = self.encoder(image)
        half = self.down(nn.functional.max_pool2d(full, 2))
        low = self.bottleneck(nn.functional.max_pool2d(half, 2))
        up = self.up(torch.cat((half, nn.functional.interpolate(low, scale_factor=2)), dim=1))
        return self.output(self.decoder(torch.cat(
            (full, nn.functional.interpolate(up, scale_factor=2)), dim=1)))


@torch.inference_mode()
def predict(model, gray, size):
    image = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    device = next(model.parameters()).device
    tensor = torch.from_numpy(image[None, None]).to(device, torch.float32) / 255
    prob = model(tensor).sigmoid()[0, 0].cpu().numpy()
    return cv2.resize(prob, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)


class CompactUNetSegmenter:
    def __init__(self, weights: str, device: torch.device) -> None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(
                f"Compact U-Net weights not found at {path}. "
                f"Copy cell_seg/outputs/unet_foreground_96.pth to {path}.")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (RuntimeError, UnpicklingError, EOFError) as exc:
            raise ValueError(f"Could not read Compact U-Net checkpoint at {path}.") from exc
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
            raise ValueError(f"Compact U-Net checkpoint at {path} must contain a 'model' state dict.")
        size = checkpoint.get("input_size")
        if type(size) is not int or size != INPUT_SIZE:
            raise ValueError(f"Compact U-Net checkpoint at {path} requires input_size={INPUT_SIZE}.")
        model = CompactUNet()
        try:
            model.load_state_dict(checkpoint["model"])
        except RuntimeError as exc:
            raise ValueError(f"Weights at {path} do not match CompactUNet.") from exc
        self.model = model.to(device).eval()

    def predict_prob(self, gray: np.ndarray) -> np.ndarray:
        return predict(self.model, gray, INPUT_SIZE)
