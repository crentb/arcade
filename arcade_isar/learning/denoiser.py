"""
denoiser.py - a learned gain for every pixel that raises the signal-to-noise ratio of an image.

Author: Cameron Renteria

Purpose
-------
A small U-Net looks at the brightness pattern of a noisy image and returns, for every
pixel, a gain between 0 and 1. Multiplying the complex image by the gain keeps what
looks like target and suppresses what looks like noise, without touching the phase.

Why this exists
---------------
The best gain for a pixel is  signal / (signal + noise)  (the Wiener gain), but the
signal power is unknown. Classical filters guess it from a fixed neighbourhood; the
network learns to guess it from the shapes that vehicles make in these images (body
edges, wheel lines), which is where its advantage comes from.

Three ways to get a training target, in decreasing need of extra data:
  supervised    the clean image itself (only available in simulation)
  noise2noise   a second, independently noisy recording of the same scene
  pulse_split   nothing extra: the pulses of one recording are split into two
                interleaved halves; each half shows the same scene with its own
                noise, so one half is the input and the other the target
The last is the radar counterpart of the Noise2Inverse method in tomography, where
projections are split into interleaved groups for the same reason.

Why a noisy target works: the loss is the squared error on the complex values, and
noise in the target that is independent of the input only adds a constant to that
loss. The gain that minimizes it is the same as for a clean target.

The network's fixed design choices (its hyperparameters)
--------------------------------------------------------
width = 16            feature maps at full resolution; the two coarser levels have 32
                      and 64. Doubling the width roughly quadruples the 164,161 weights.
three resolutions     full, half and quarter size. Each coarser level doubles how far
                      an output pixel can "see"; with three, about 40 x 40 input pixels.
3 x 3 convolutions    the smallest kernel that looks at a pixel's neighbours
ReLU activation       the rectified linear unit, max(0, x): the standard simple choice
sigmoid output        squeezes the output into the range 0 to 1, as a gain must be
no normalization      inputs are already on a fixed scale (decibels above the noise),
layers                so the layers that re-scale activations are not needed
The settings of the training itself (learning rate, batch size, number of steps) are
listed and explained in scripts/04_train_denoiser.py.

Inputs / Outputs
----------------
`features` turns a complex image and its noise power into the network input;
`GainUNet` maps that input to the gain; `denoise` applies both to a whole image.

Side effects / non-obvious behaviour
------------------------------------
* Images are divided by their own noise level before the network sees them, so one
  network serves every noise level, and nothing depends on absolute calibration.
* Height and width must be multiples of 4 inside the network (it halves the size
  twice); `denoise` pads the image by mirroring its edges and crops the result back.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_FLOOR_DB = -30.0  # input clip: 30 decibels below the noise level
FEATURE_CEIL_DB = 50.0  # input clip: 50 decibels above the noise level


# --- 1. Network input ---------------------------------------------------------------------------
def features(image: torch.Tensor, noise_power: torch.Tensor | float) -> torch.Tensor:
    """Brightness in decibels relative to the noise level, clipped and scaled to about [-1.5, 2.5].

    `image` is a complex tensor (..., height, width); the result is real, same shape.
    A pixel at the noise level gives 0; one that is 20 decibels above it gives 1.0; the
    strongest scatterers (40 decibels above) give 2.0.
    """
    ratio = (image.real**2 + image.imag**2) / noise_power
    decibels = 10.0 * torch.log10(ratio + 1e-4)  # the small constant keeps the logarithm finite
    return torch.clamp(decibels, FEATURE_FLOOR_DB, FEATURE_CEIL_DB) / 20.0


# --- 2. The network -----------------------------------------------------------------------------
def _block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Two 3 x 3 convolutions, each followed by a rectified linear unit: the building block of every level."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class GainUNet(nn.Module):
    """A U-Net with three resolutions (full, half, quarter) that outputs a gain between 0 and 1.

    The name describes the shape of the computation: down one side to coarser
    resolutions, back up the other, with the fine-resolution features carried across.
    The two coarser levels let each output pixel see a neighbourhood of roughly
    40 x 40 pixels, enough to follow a body edge or a wheel line, at a cost of about
    164,000 weights with the default width of 16.
    """

    def __init__(self, width: int = 16):
        super().__init__()
        w = width
        self.enc1 = _block(1, w)  # full resolution
        self.down1 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)  # halves height and width
        self.enc2 = _block(2 * w, 2 * w)  # half resolution
        self.down2 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
        self.enc3 = _block(4 * w, 4 * w)  # quarter resolution
        self.dec2 = _block(4 * w + 2 * w, 2 * w)  # back at half resolution
        self.dec1 = _block(2 * w + w, w)  # back at full resolution
        self.head = nn.Conv2d(w, 1, 1)  # one output number per pixel
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, height, width) features -> (batch, 1, height, width) gain.

        The path of one 64 x 128 patch through the network (width 16):
          enc1: 64 x 128 with 16 feature maps      (fine detail)
          enc2: 32 x 64  with 32 feature maps      (after down1)
          enc3: 16 x 32  with 64 feature maps      (after down2: the widest view)
          dec2: enc3 enlarged to 32 x 64, joined with enc2 -> 32 feature maps
          dec1: dec2 enlarged to 64 x 128, joined with enc1 -> 16 feature maps
          head + sigmoid: 64 x 128, one gain per pixel
        """
        e1 = self.enc1(x)
        e2 = self.enc2(F.relu(self.down1(e1)))
        e3 = self.enc3(F.relu(self.down2(e2)))
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="nearest"), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], dim=1))
        return torch.sigmoid(self.head(d1))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable weights."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- 3. Loss ------------------------------------------------------------------------------------
def gain_loss(
    gain: torch.Tensor, noisy: torch.Tensor, target: torch.Tensor, noise_power: torch.Tensor
) -> torch.Tensor:
    """Mean squared error of (gain x noisy) against the target, in units of the input's noise power.

    gain: (batch, 1, height, width) real; noisy, target: (batch, height, width) complex;
    noise_power: (batch,).
    Reading the value: 1.0 means "as bad as leaving all the noise in" (a gain of 1
    against a clean target); 0 would be a perfect estimate. With a noisy target the
    target's own noise adds a constant that no network can remove.
    """
    error = gain[:, 0] * noisy - target
    per_image = (error.real**2 + error.imag**2).mean(dim=(-2, -1)) / noise_power
    return per_image.mean()


# --- 4. Applying a trained network to a whole image ---------------------------------------------
@torch.no_grad()
def predict_gain(model: nn.Module, image: np.ndarray, noise_power: float) -> np.ndarray:
    """The gain map of one complex image (NumPy array in, NumPy array out)."""
    x = torch.from_numpy(np.ascontiguousarray(image)).to(torch.complex64)
    f = features(x, float(noise_power))[None, None]
    height, width = f.shape[-2:]
    # The network halves the size twice, so both sides must be multiples of 4:
    # 266 rows need 2 more (268), 1200 columns need none.
    pad_rows, pad_cols = (-height) % 4, (-width) % 4
    f = F.pad(f, (0, pad_cols, 0, pad_rows), mode="reflect")
    model.eval()
    return model(f)[0, 0, :height, :width].numpy()


def denoise(model: nn.Module, image: np.ndarray, noise_power: float | None = None) -> np.ndarray:
    """Denoised complex image: the network's gain times the input.

    The noise power is estimated from the image (median of the power / ln 2) when not given.
    """
    if noise_power is None:
        noise_power = float(np.median(np.abs(image) ** 2) / np.log(2.0))
    return image * predict_gain(model, image, noise_power)


# --- 5. Saving and loading ----------------------------------------------------------------------
def save(model: GainUNet, path, **record) -> None:
    """Write the weights with the width needed to rebuild the network and a training record."""
    torch.save(
        {"width": model.width, "state": model.state_dict(), "record": record, "author": "Cameron Renteria"},
        path,
    )


def load(path) -> tuple[GainUNet, dict]:
    """Rebuild a saved network; returns (model, training record). Loads numbers only, never code."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = GainUNet(stored["width"])
    model.load_state_dict(stored["state"])
    model.eval()
    return model, stored.get("record", {})
