"""
Batched CUDA port of the calibrated OV7670 + DE10-Lite RGB565 simulator.
Expects [B, 3, 480, 640] uint8 RGB tensors on GPU; returns [B, 3, 240, 320] float32 in [0, 1].
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_gauss_kernel(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    k = k / k.sum()
    return k.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)  # [3, 1, k, k]


class GPUOV7670Simulator(nn.Module):
    def __init__(self, sensor_h: int = 480, sensor_w: int = 640, out_h: int = 240, out_w: int = 320):
        super().__init__()
        self.out_size = (out_h, out_w)

        yy = torch.linspace(-1.0, 1.0, sensor_h).view(1, 1, sensor_h, 1)
        xx = torch.linspace(-1.0, 1.0, sensor_w).view(1, 1, 1, sensor_w)
        self.register_buffer("r2", torch.clamp(xx * xx + yy * yy, 0.0, 2.0))
        self.register_buffer("x_coords", torch.arange(sensor_w).view(1, 1, 1, sensor_w))

        self.register_buffer("k_opt", _make_gauss_kernel(3, 0.55))
        self.register_buffer("k_edge", _make_gauss_kernel(5, 0.70))

    @torch.no_grad()
    def forward(
        self,
        imgs_u8_rgb: torch.Tensor,
        is_ov7670: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """
        imgs_u8_rgb: [B, 3, 480, 640] uint8 RGB tensor on CUDA
        is_ov7670:   [B] bool tensor (True = real hardware frame, skip simulation)
        """
        x = imgs_u8_rgb.float()
        sim_mask = ~is_ov7670.to(x.device, dtype=torch.bool)

        if sim_mask.any():
            xs = x[sim_mask]
            n = xs.shape[0]
            dev = xs.device
            gen = torch.Generator(device=dev).manual_seed(1234) if deterministic else None

            def sample(lo: float, hi: float, shape=(n, 1, 1, 1)) -> torch.Tensor:
                if deterministic:
                    return torch.full(shape, 0.5 * (lo + hi), device=dev)
                return torch.empty(shape, device=dev).uniform_(lo, hi)

            # 1. Optical blur + radial vignette
            blurred_opt = F.conv2d(F.pad(xs, (1, 1, 1, 1), mode="replicate"), self.k_opt, groups=3)
            blur_mix = sample(0.25, 0.90)
            xs = xs + blur_mix * (blurred_opt - xs)

            vig = sample(0.04, 0.14)
            xs = xs * (1.0 - 0.5 * vig * self.r2)

            # 2. Exposure gain + black floor
            xs = (xs * sample(0.85, 1.00) + sample(-4.0, 4.0)).clamp_(0.0, 255.0)

            # 3. Bayer shot + AGC read + chroma noise with 50/50 2x2 demosaic blend
            luma = 0.299 * xs[:, 0:1] + 0.587 * xs[:, 1:2] + 0.114 * xs[:, 2:3]
            shot_k = sample(0.04, 0.12)
            read_std = sample(3.5, 7.0)
            chroma_std = sample(1.5, 4.0)

            luma_std = torch.sqrt(luma.clamp(min=0.0) * shot_k + read_std * read_std)
            luma_n = torch.randn(luma.shape, device=dev, generator=gen) * luma_std
            chroma_n = torch.randn(xs.shape, device=dev, generator=gen) * chroma_std
            noise = luma_n + chroma_n
            noise_2x2 = F.avg_pool2d(F.pad(noise, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
            xs = (xs + 0.5 * noise + 0.5 * noise_2x2).clamp_(0.0, 255.0)

            # 4. Advanced AWB drift (RGB order)
            if not deterministic:
                gains = sample(0.95, 1.05, shape=(n, 3, 1, 1))
                cast_roll = torch.rand((n, 1, 1, 1), device=dev)
                warm = torch.tensor([1.04, 1.05, 0.82], device=dev).view(1, 3, 1, 1)
                cool = torch.tensor([0.90, 1.02, 1.12], device=dev).view(1, 3, 1, 1)
                gains = torch.where(cast_roll < 0.04, gains * warm, gains)
                gains = torch.where((cast_roll >= 0.04) & (cast_roll < 0.08), gains * cool, gains)
                xs = (xs * gains).clamp_(0.0, 255.0)

            # 5. Gamma, contrast, soft highlight roll-off (knee=175), saturation
            gamma = sample(1.05, 1.25)
            xs = 255.0 * torch.pow((xs / 255.0).clamp(1e-6, 1.0), gamma)

            contrast = sample(1.05, 1.18)
            xs = ((xs - 128.0) * contrast + 128.0).clamp_(0.0, 255.0)

            knee = 175.0
            white_ceil = sample(220.0, 240.0)
            slope = (white_ceil - knee) / (255.0 - knee)
            xs = torch.where(xs > knee, knee + (xs - knee) * slope, xs)

            sat = sample(1.05, 1.22)
            gray = 0.299 * xs[:, 0:1] + 0.587 * xs[:, 1:2] + 0.114 * xs[:, 2:3]
            xs = (gray + (xs - gray) * sat).clamp_(0.0, 255.0)

            # 6. Hardware EDGE=0x03 unsharp mask (sigma=0.7)
            blurred_edge = F.conv2d(F.pad(xs, (2, 2, 2, 2), mode="replicate"), self.k_edge, groups=3)
            edge_amt = sample(0.55, 0.95)
            xs = (xs + edge_amt * (xs - blurred_edge)).clamp_(0.0, 255.0)

            # 7. Left-edge black bar (8-16 px)
            if deterministic:
                bar_w = torch.full((n, 1, 1, 1), 14, device=dev)
            else:
                has_bar = (torch.rand((n, 1, 1, 1), device=dev) < 0.70).long()
                bar_w = torch.randint(8, 17, (n, 1, 1, 1), device=dev) * has_bar
            xs = torch.where(self.x_coords < bar_w, torch.zeros_like(xs), xs)

            # 8. Bit-exact RGB565 truncation (R=5, G=6, B=5)
            xs = xs.round().clamp_(0.0, 255.0)
            r = torch.floor(xs[:, 0:1] / 8.0) * 8.0
            g = torch.floor(xs[:, 1:2] / 4.0) * 4.0
            b = torch.floor(xs[:, 2:3] / 8.0) * 8.0
            x[sim_mask] = torch.cat([r, g, b], dim=1)

        # Downsample 640x480 -> 320x240 on GPU and scale to [0, 1]
        return F.interpolate(x, size=self.out_size, mode="area") / 255.0