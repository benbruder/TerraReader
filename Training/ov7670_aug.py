"""
Physically-ordered OV7670 + DE10-Lite RGB565 sensor simulator and 4-corner
data augmentation module for FPGAPlateNet.

Calibrated for:
  - OV7670 @ 640x480 RGB565
  - Advanced AWB + Color Matrix enabled (COM8=0xE7, COM16=0x08, AWBCTR0=0x9F)
  - Mild hardware edge enhancement (EDGE=0x03) and contrast boost (0x56=0x48)
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class OV7670Config:
    """Sensor & ISP ranges calibrated to post-AWB + EDGE=0x03 DE10-Lite captures."""
    sensor_w: int = 640
    sensor_h: int = 480

    # Optics (applied at 640x480)
    blur_sigma_range: tuple[float, float] = (0.25, 0.70)
    motion_blur_prob: float = 0.15
    motion_blur_len_range: tuple[int, int] = (3, 7)
    vignette_strength_range: tuple[float, float] = (0.04, 0.14)

    # Exposure, shadow depth, highlight headroom
    exposure_gain_range: tuple[float, float] = (0.85, 1.00)
    black_floor_range: tuple[float, float] = (-4.0, 4.0)      # Deeper shadows, no milky lift
    highlight_clip_range: tuple[float, float] = (220.0, 245.0)
    gamma_range: tuple[float, float] = (1.05, 1.25)           # >1.0 enriches midtones/shadows

    # Bayer shot + AGC read noise (fixed scale)
    shot_noise_range: tuple[float, float] = (0.04, 0.12)      # Real luma-domain shot variance
    read_noise_range: tuple[float, float] = (3.5, 7.0)
    chroma_noise_range: tuple[float, float] = (1.5, 4.0)

    # On-chip ISP: Advanced AWB drift, Saturation, Contrast (0x56=0x48), EDGE (0x3F=0x03)
    awb_gain_jitter: float = 0.05
    awb_strong_cast_prob: float = 0.08
    saturation_range: tuple[float, float] = (0.68, 0.78)      # Matches richer red on car.jpg
    contrast_range: tuple[float, float] = (1.35, 1.40)
    edge_enhance_range: tuple[float, float] = (1.45, 2.05)

    # Hardware quirks
    left_bar_prob: float = 0.70
    left_bar_px_range: tuple[int, int] = (8, 16)
    rgb565_mode: str = "zero"                                 # "zero" (MSB<<3) or "replicate"


def quantize_rgb565_bgr(img_bgr: np.ndarray, mode: str = "zero") -> np.ndarray:
    """Bit-exact RGB565 quantization on a uint8 BGR array (B=5, G=6, R=5 bits)."""
    b = img_bgr[:, :, 0]
    g = img_bgr[:, :, 1]
    r = img_bgr[:, :, 2]

    if mode == "replicate":
        b_q = (b & 0xF8) | (b >> 5)
        g_q = (g & 0xFC) | (g >> 6)
        r_q = (r & 0xF8) | (r >> 5)
    else:  # "zero": standard truncation when FPGA pads LSBs with 0
        b_q = b & 0xF8
        g_q = g & 0xFC
        r_q = r & 0xF8

    return np.stack([b_q, g_q, r_q], axis=-1)


def _apply_motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = k.sum()
    if s > 1e-6:
        k /= s
    return cv2.filter2D(img, -1, k)


def simulate_ov7670(
    img_bgr: np.ndarray,
    out_size: tuple[int, int] | None = None,
    cfg: OV7670Config | None = None,
    rng: np.random.Generator | None = None,
    deterministic: bool = False,
    downsample_interp: int = cv2.INTER_AREA,
) -> np.ndarray:
    """
    Simulates the OV7670 optical + Bayer + ISP + RGB565 pipeline at native 640x480,
    then optionally downsamples to out_size=(W, H) for FPGAPlateNet.

    Set deterministic=True for reproducible validation benchmarking.
    """
    cfg = cfg or OV7670Config()
    rng = rng or np.random.default_rng()

    def sample(lo: float, hi: float) -> float:
        return 0.5 * (lo + hi) if deterministic else float(rng.uniform(lo, hi))

    # 1. Resize into native OV7670 640x480 sensor frame
    if (img_bgr.shape[1], img_bgr.shape[0]) != (cfg.sensor_w, cfg.sensor_h):
        x = cv2.resize(img_bgr, (cfg.sensor_w, cfg.sensor_h), interpolation=cv2.INTER_AREA)
    else:
        x = img_bgr.copy()
    x = x.astype(np.float32)

    # 2. Plastic lens optical blur + occasional 15 fps motion blur
    sigma = sample(*cfg.blur_sigma_range)
    if sigma > 0.1:
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if (not deterministic) and (rng.random() < cfg.motion_blur_prob):
        mlen = int(rng.integers(cfg.motion_blur_len_range[0], cfg.motion_blur_len_range[1] + 1))
        if mlen % 2 == 0:
            mlen += 1
        x = _apply_motion_blur(x, mlen, float(rng.uniform(-25.0, 25.0)))

    # Subtle radial vignetting
    vig = sample(*cfg.vignette_strength_range)
    if vig > 0.0:
        yy, xx = np.ogrid[-1:1:complex(cfg.sensor_h), -1:1:complex(cfg.sensor_w)]
        r2 = np.clip(xx * xx + yy * yy, 0.0, 2.0)
        mask = (1.0 - vig * 0.5 * r2).astype(np.float32)
        x *= mask[:, :, None]

    # 3. Exposure gain, highlight clipping, lifted black floor
    exp_gain = sample(*cfg.exposure_gain_range)
    black_floor = sample(*cfg.black_floor_range)
    x = np.clip(x * exp_gain + black_floor, 0.0, 255.0)

    # 4. Bayer shot noise + AGC read noise + mild 2x2 demosaic spatial correlation
    shot_k = sample(*cfg.shot_noise_range)
    read_std = sample(*cfg.read_noise_range)
    chroma_std = sample(*cfg.chroma_noise_range)

    # Luminance-coupled shot + read noise
    luma = 0.114 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.299 * x[:, :, 2]
    luma_std = np.sqrt(np.maximum(luma, 0.0) * shot_k + read_std * read_std)
    luma_noise = rng.normal(0.0, 1.0, size=(cfg.sensor_h, cfg.sensor_w)).astype(np.float32) * luma_std
    chroma_noise = rng.normal(0.0, chroma_std, size=x.shape).astype(np.float32)

    noise = luma_noise[:, :, None] + chroma_noise
    # Mild 2x2 box filter simulates Bayer demosaic grain clumping
    noise = cv2.blur(noise, (2, 2))
    x = np.clip(x + noise, 0.0, 255.0)

    # 5. OV7670 ISP: Advanced AWB drift, Gamma, Contrast (0x56=0x48), EDGE (0x3F=0x03)
    if deterministic:
        gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    else:
        j = cfg.awb_gain_jitter
        gains = rng.uniform(1.0 - j, 1.0 + j, size=3).astype(np.float32)
        if rng.random() < cfg.awb_strong_cast_prob:
            # Occasional warm yellow-green or cool cyan indoor lighting drift (BGR order)
            if rng.random() < 0.5:
                gains *= np.array([0.82, 1.05, 1.04], dtype=np.float32)
            else:
                gains *= np.array([1.12, 1.02, 0.90], dtype=np.float32)
    x = np.clip(x * gains[None, None, :], 0.0, 255.0)

    gamma = sample(*cfg.gamma_range)
    x = 255.0 * np.power(np.clip(x / 255.0, 0.0, 1.0), gamma)

    contrast = sample(*cfg.contrast_range)
    x = np.clip((x - 128.0) * contrast + 128.0, 0.0, 255.0)

    sat = sample(*cfg.saturation_range)
    if abs(sat - 1.0) > 1e-3:
        gray = (0.114 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.299 * x[:, :, 2])[:, :, None]
        x = np.clip(gray + (x - gray) * sat, 0.0, 255.0)

    # Hardware EDGE=0x03 runs AFTER noise in the OV7670 ISP
    edge_amt = sample(*cfg.edge_enhance_range)
    if edge_amt > 0.0:
        blurred = cv2.GaussianBlur(x, (0, 0), sigmaX=0.8)
        x = np.clip(x + edge_amt * (x - blurred), 0.0, 255.0)

    # 6. Optional left-edge HSTART/HREF black bar (0-16 px at 640x480)
    if deterministic or (rng.random() < cfg.left_bar_prob):
        bar_px = 14 if deterministic else int(rng.integers(cfg.left_bar_px_range[0], cfg.left_bar_px_range[1] + 1))
        x[:, :bar_px, :] = 0.0

    # 7. Exact RGB565 quantization (matches SDRAM storage on DE10-Lite)
    out = quantize_rgb565_bgr(np.round(x).astype(np.uint8), mode=cfg.rgb565_mode)

    # 8. Downsample to FPGAPlateNet input resolution (e.g., (224, 168) or (320, 240))
    if out_size is not None and (out.shape[1], out.shape[0]) != out_size:
        out = cv2.resize(out, out_size, interpolation=downsample_interp)

    return out


def augment_quad_sample(
    img_bgr: np.ndarray,
    corners_px: np.ndarray,
    out_size: tuple[int, int] = (224, 168),
    cfg: OV7670Config | None = None,
    rng: np.random.Generator | None = None,
    scale_range: tuple[float, float] = (0.45, 1.05),
    rot_deg: float = 12.0,
    persp_jitter: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies 4:3 aspect-preserving geometric + perspective augmentation to a real photo
    and its 4-corner quad [TL, TR, BR, BL] in pixel coords, then passes through simulate_ov7670().

    Returns:
      aug_bgr:      uint8 [H_out, W_out, 3]
      corners_norm: float32 [4, 2] normalized to [0, 1] in out_size coordinates
    """
    rng = rng or np.random.default_rng()
    h, w = img_bgr.shape[:2]
    dst_w, dst_h = 640, 480

    # 1. Fit source into 4:3 canvas with random zoom-out (teaches distant/small plates)
    base_scale = min(dst_w / w, dst_h / h)
    scale = base_scale * float(rng.uniform(*scale_range))
    angle = float(rng.uniform(-rot_deg, rot_deg))

    # Build affine around image center, placing plate safely inside frame
    M_aff = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    tx = (dst_w / 2.0 - w / 2.0) + float(rng.uniform(-0.15, 0.15)) * dst_w
    ty = (dst_h / 2.0 - h / 2.0) + float(rng.uniform(-0.15, 0.15)) * dst_h
    M_aff[0, 2] += tx
    M_aff[1, 2] += ty

    H_aff = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float32)

    # 2. Random mild perspective warp in 640x480 space
    src_box = np.array([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]], dtype=np.float32)
    jitter = np.stack([
        rng.uniform(-persp_jitter, persp_jitter, size=4) * dst_w,
        rng.uniform(-persp_jitter, persp_jitter, size=4) * dst_h,
    ], axis=-1).astype(np.float32)
    H_persp = cv2.getPerspectiveTransform(src_box, src_box + jitter)
    H = H_persp @ H_aff

    warped_corners = cv2.perspectiveTransform(
        corners_px.reshape(1, 4, 2).astype(np.float32), H
    ).reshape(4, 2)

    # If random shift pushed any corner outside 640x480, recenter onto the plate
    if (
        warped_corners[:, 0].min() < 18
        or warped_corners[:, 0].max() > dst_w - 8
        or warped_corners[:, 1].min() < 8
        or warped_corners[:, 1].max() > dst_h - 8
    ):
        cx, cy = warped_corners.mean(axis=0)
        shift_x = float(rng.uniform(0.25, 0.75) * dst_w - cx)
        shift_y = float(rng.uniform(0.25, 0.75) * dst_h - cy)
        T = np.array([[1, 0, shift_x], [0, 1, shift_y], [0, 0, 1]], dtype=np.float32)
        H = T @ H
        warped_corners = cv2.perspectiveTransform(
            corners_px.reshape(1, 4, 2).astype(np.float32), H
        ).reshape(4, 2)

    warped_img = cv2.warpPerspective(
        img_bgr, H, (dst_w, dst_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    sim_img = simulate_ov7670(warped_img, out_size=out_size, cfg=cfg, rng=rng)
    corners_norm = warped_corners / np.array([dst_w, dst_h], dtype=np.float32)
    corners_norm = np.clip(corners_norm, 0.0, 1.0)
    return sim_img, corners_norm


def paste_plate_on_bg(
    bg_bgr: np.ndarray,
    plate_crop_bgr: np.ndarray,
    out_size: tuple[int, int] = (224, 168),
    cfg: OV7670Config | None = None,
    rng: np.random.Generator | None = None,
    width_frac_range: tuple[float, float] = (0.09, 0.34),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Composites a real rectified US plate crop onto a background photo with random
    3D-like perspective, local lighting adaptation, optional dark frame border,
    and feathered edges, then runs simulate_ov7670().

    Returns:
      sim_img:      uint8 [H_out, W_out, 3]
      corners_norm: float32 [4, 2] normalized [TL, TR, BR, BL]
    """
    rng = rng or np.random.default_rng()
    dst_w, dst_h = 640, 480
    canvas = cv2.resize(bg_bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA).copy()

    ph, pw = plate_crop_bgr.shape[:2]
    plate = plate_crop_bgr.copy()

    # Optional thin dark border simulating a plate recess or dealer frame (outside true corners)
    pad = 0
    if rng.random() < 0.45:
        pad = int(rng.integers(2, 6))
        frame_val = int(rng.integers(10, 45))
        plate = cv2.copyMakeBorder(
            plate, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(frame_val, frame_val, frame_val)
        )

    th, tw = plate.shape[:2]
    # True inner corners (excluding any synthetic frame border)
    inner_src = np.array(
        [[pad, pad], [tw - 1 - pad, pad], [tw - 1 - pad, th - 1 - pad], [pad, th - 1 - pad]],
        dtype=np.float32,
    )
    outer_src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)

    # Target size & 2:1 US aspect ratio with perspective skew
    plate_w = float(rng.uniform(*width_frac_range)) * dst_w
    plate_h = plate_w / float(rng.uniform(1.85, 2.15))

    cx = float(rng.uniform(0.16, 0.84)) * dst_w
    cy = float(rng.uniform(0.18, 0.82)) * dst_h

    # Base rectangle centered at (0, 0)
    hw, hh = plate_w / 2.0, plate_h / 2.0
    quad = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)

    # Simulate yaw/pitch foreshortening + roll
    yaw = float(rng.uniform(-0.28, 0.28))
    pitch = float(rng.uniform(-0.18, 0.18))
    quad[0, 1] *= 1.0 - yaw
    quad[3, 1] *= 1.0 - yaw
    quad[1, 1] *= 1.0 + yaw
    quad[2, 1] *= 1.0 + yaw
    quad[0, 0] *= 1.0 - pitch
    quad[1, 0] *= 1.0 - pitch
    quad[2, 0] *= 1.0 + pitch
    quad[3, 0] *= 1.0 + pitch

    roll = np.deg2rad(float(rng.uniform(-16.0, 16.0)))
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    outer_dst = (quad @ R.T) + np.array([cx, cy], dtype=np.float32)

    # Match plate brightness gently toward local background patch to prevent seam shortcuts
    x0 = int(np.clip(outer_dst[:, 0].min(), 0, dst_w - 2))
    x1 = int(np.clip(outer_dst[:, 0].max(), x0 + 1, dst_w))
    y0 = int(np.clip(outer_dst[:, 1].min(), 0, dst_h - 2))
    y1 = int(np.clip(outer_dst[:, 1].max(), y0 + 1, dst_h))
    bg_luma = float(canvas[y0:y1, x0:x1].mean())
    pl_luma = max(float(plate.mean()), 1.0)
    blend_gain = np.clip((0.65 + 0.35 * (bg_luma / pl_luma)) * float(rng.uniform(0.85, 1.15)), 0.55, 1.35)
    plate = np.clip(plate.astype(np.float32) * blend_gain, 0, 255).astype(np.uint8)

    H = cv2.getPerspectiveTransform(outer_src, outer_dst)
    warped_plate = cv2.warpPerspective(plate, H, (dst_w, dst_h), flags=cv2.INTER_LINEAR)

    # Soft-edged alpha mask for realistic blending
    mask = np.full((th, tw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(mask, H, (dst_w, dst_h), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.GaussianBlur(warped_mask, (3, 3), 0).astype(np.float32) / 255.0

    canvas = (
        warped_plate.astype(np.float32) * warped_mask[:, :, None]
        + canvas.astype(np.float32) * (1.0 - warped_mask[:, :, None])
    )
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    # Project exact inner plate corners through H
    inner_dst = cv2.perspectiveTransform(inner_src.reshape(1, 4, 2), H).reshape(4, 2)
    sim_img = simulate_ov7670(canvas, out_size=out_size, cfg=cfg, rng=rng)
    corners_norm = np.clip(inner_dst / np.array([dst_w, dst_h], dtype=np.float32), 0.0, 1.0)
    return sim_img, corners_norm


def _build_preview_grid(img_path: Path, out_path: Path, seed: int = 42):
    """Generates a 2x2 grid: Original | Deterministic OV7670 | 2 Random OV7670 samples."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    orig = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(seed)
    det = simulate_ov7670(orig, out_size=None, rng=rng, deterministic=True)
    rnd1 = simulate_ov7670(orig, out_size=None, rng=rng, deterministic=False)
    rnd2 = simulate_ov7670(orig, out_size=None, rng=rng, deterministic=False)

    def label(im: np.ndarray, text: str) -> np.ndarray:
        out = im.copy()
        cv2.rectangle(out, (8, 8), (330, 38), (0, 0, 0), -1)
        cv2.putText(out, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return out

    top = np.hstack([label(orig, "Original (640x480)"), label(det, "OV7670 Sim (Nominal)")])
    bot = np.hstack([label(rnd1, "OV7670 Sim (Rand 1)"), label(rnd2, "OV7670 Sim (Rand 2)")])
    grid = np.vstack([top, bot])
    cv2.imwrite(str(out_path), grid)
    print(f"Saved visual calibration grid -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview OV7670 sensor simulation on an image.")
    parser.add_argument("image", type=Path, help="Path to a reference clean image (e.g. phone photo)")
    parser.add_argument("--out", type=Path, default=Path("ov7670_sim_preview.png"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _build_preview_grid(args.image, args.out, seed=args.seed)