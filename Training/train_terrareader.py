"""
GPU-accelerated FP32 baseline trainer for FPGAPlateNet (320x240 -> 20x15 4-corner detector)
sized for the Terasic DE10-Lite (Intel MAX 10 10M50DAF484C7G).

- Pre-loads resized images (max side 800 px) and plate_bank/ into RAM once (~0.5 GB)
- Runs lightweight geometric warps on CPU, transfers uint8 640x480 frames to CUDA
- Runs batched OV7670 sensor simulation + 320x240 downsampling on GPU (ov7670_gpu.py)
- Keeps --workers 0 and pin_memory=False for low, stable RAM usage on 16 GB Windows systems
"""

from __future__ import annotations
import argparse
import gc
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from ov7670_aug import augment_quad_sample, paste_plate_on_bg
from ov7670_gpu import GPUOV7670Simulator

SENSOR_W, SENSOR_H = 640, 480
IN_W, IN_H = 320, 240
STRIDE = 16
GRID_W, GRID_H = IN_W // STRIDE, IN_H // STRIDE  # 20 x 15
VALID_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# 1. FPGA-Friendly 4-Corner Detector (~27.5k params, ~27.5 KB INT8)
# ---------------------------------------------------------------------------
class ConvBNReLU6(nn.Sequential):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        )


class DSConvBlock(nn.Sequential):
    """Depthwise 3x3 + Pointwise 1x1 block (BN-foldable for INT8 FPGA export)."""
    def __init__(self, in_c: int, out_c: int, s: int = 1):
        super().__init__(
            ConvBNReLU6(in_c, in_c, k=3, s=s, p=1, groups=in_c),
            ConvBNReLU6(in_c, out_c, k=1, s=1, p=0, groups=1),
        )


class FPGAPlateNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBNReLU6(3, 16, k=3, s=2, p=1)   # 320x240 -> 160x120
        self.features = nn.Sequential(
            DSConvBlock(16, 32, s=2),                   # 160x120 -> 80x60
            DSConvBlock(32, 32, s=1),
            DSConvBlock(32, 64, s=2),                   # 80x60   -> 40x30
            DSConvBlock(64, 64, s=1),
            DSConvBlock(64, 96, s=2),                   # 40x30   -> 20x15
            DSConvBlock(96, 96, s=1),
            DSConvBlock(96, 96, s=1),
        )
        self.head = nn.Conv2d(96, 9, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.constant_(self.head.bias[0], -4.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(x)))


# ---------------------------------------------------------------------------
# 2. Geometry Helpers & RAM-Cached Dataset
# ---------------------------------------------------------------------------
def read_quads_norm(lbl_path: Path) -> np.ndarray:
    quads = []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 9:
                q = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(4, 2)
                quads.append(q)
    return np.stack(quads, axis=0) if quads else np.zeros((0, 4, 2), dtype=np.float32)


def load_resized_bgr(img_path: Path, max_side: int = 800) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def augment_real_ov7670_quad(
    img_bgr: np.ndarray,
    corners_px: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Geometric-only augmentation for real OV7670 frames (returns 640x480 uint8 BGR)."""
    h, w = img_bgr.shape[:2]
    scale = float(rng.uniform(0.75, 1.12))
    angle = float(rng.uniform(-10.0, 10.0))
    M_aff = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M_aff[0, 2] += float(rng.uniform(-0.12, 0.12)) * w
    M_aff[1, 2] += float(rng.uniform(-0.12, 0.12)) * h
    H_aff = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float32)

    src_box = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    jitter = np.stack([
        rng.uniform(-0.03, 0.03, size=4) * w,
        rng.uniform(-0.03, 0.03, size=4) * h,
    ], axis=-1).astype(np.float32)
    H = cv2.getPerspectiveTransform(src_box, src_box + jitter) @ H_aff

    warped_c = cv2.perspectiveTransform(corners_px.reshape(1, 4, 2), H).reshape(4, 2)
    if (
        warped_c[:, 0].min() < 12 or warped_c[:, 0].max() > w - 8
        or warped_c[:, 1].min() < 8 or warped_c[:, 1].max() > h - 8
    ):
        cx, cy = warped_c.mean(axis=0)
        T = np.array([
            [1, 0, float(rng.uniform(0.25, 0.75) * w - cx)],
            [0, 1, float(rng.uniform(0.25, 0.75) * h - cy)],
            [0, 0, 1],
        ], dtype=np.float32)
        H = T @ H
        warped_c = cv2.perspectiveTransform(corners_px.reshape(1, 4, 2), H).reshape(4, 2)

    warped = cv2.warpPerspective(img_bgr, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if (w, h) != (SENSOR_W, SENSOR_H):
        warped = cv2.resize(warped, (SENSOR_W, SENSOR_H), interpolation=cv2.INTER_AREA)
    corners_norm = np.clip(warped_c / np.array([w, h], dtype=np.float32), 0.0, 1.0)
    return warped, corners_norm


def encode_targets(quads_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_obj = np.zeros((1, GRID_H, GRID_W), dtype=np.float32)
    target_reg = np.zeros((8, GRID_H, GRID_W), dtype=np.float32)
    sigma = 1.2

    yy, xx = np.mgrid[0:GRID_H, 0:GRID_W]
    for q in quads_norm:
        cx, cy = float(q[:, 0].mean()), float(q[:, 1].mean())
        gx = int(np.clip(cx * GRID_W, 0, GRID_W - 1))
        gy = int(np.clip(cy * GRID_H, 0, GRID_H - 1))

        # Smooth Gaussian heatmap (peak = 1.0 at (gx, gy))
        g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
        g[gy, gx] = 1.0
        target_obj[0] = np.maximum(target_obj[0], g)

        # Supervise corner offsets across the 3x3 neighborhood around (gx, gy)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = gy + dy, gx + dx
                if 0 <= ny < GRID_H and 0 <= nx < GRID_W:
                    cell_cx = (nx + 0.5) / GRID_W
                    cell_cy = (ny + 0.5) / GRID_H
                    offs = np.empty(8, dtype=np.float32)
                    offs[0::2] = q[:, 0] - cell_cx
                    offs[1::2] = q[:, 1] - cell_cy
                    target_reg[:, ny, nx] = offs

    return target_obj, target_reg


def bgr_to_u8_rgb_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))  # uint8 [3, 480, 640]


class PlateDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        split: str,
        train: bool,
        paste_prob: float = 0.15,
        seed: int = 42,
    ):
        self.train = train
        self.paste_prob = paste_prob if train else 0.0
        self.rng = np.random.default_rng(seed)

        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        bank_dir = dataset_dir / "plate_bank"

        self.img_cache: dict[Path, np.ndarray] = {}
        self.bank_cache: list[np.ndarray] = []
        self.neg_paths: list[Path] = []
        self.samples: list[dict] = []

        if train and bank_dir.exists():
            for bp in sorted(bank_dir.glob("*.png")):
                crop = cv2.imread(str(bp))
                if crop is not None:
                    self.bank_cache.append(crop)

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            quads = read_quads_norm(lbl_path)
            is_ov = img_path.stem.lower().startswith("ov7670_")
            is_neg = len(quads) == 0

            # Pre-load resized image once into RAM (640x480 for val/neg/ov7670, max 800 px for train pos)
            if is_ov or (not train) or is_neg:
                im = load_resized_bgr(img_path, max_side=800)
                if (im.shape[1], im.shape[0]) != (SENSOR_W, SENSOR_H):
                    im = cv2.resize(im, (SENSOR_W, SENSOR_H), interpolation=cv2.INTER_AREA)
                self.img_cache[img_path] = im
            else:
                self.img_cache[img_path] = load_resized_bgr(img_path, max_side=800)

            rec = {
                "img_path": img_path,
                "quads": quads,
                "is_ov7670": is_ov,
                "is_neg": is_neg,
                "source": "ov7670" if is_ov else ("phone" if img_path.stem.startswith("phone_") else "rf"),
            }
            if is_neg:
                self.neg_paths.append(img_path)

            if train:
                reps = 3 if is_ov else (2 if rec["source"] == "phone" else 1)
                self.samples.extend([rec] * reps)
            else:
                self.samples.append(rec)

        mb = sum(im.nbytes for im in self.img_cache.values()) / (1024 * 1024)
        mb += sum(im.nbytes for im in self.bank_cache) / (1024 * 1024)
        print(f"  [{split}] Cached {len(self.img_cache)} images + {len(self.bank_cache)} bank crops in RAM ({mb:.1f} MB)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        is_ov_out = rec["is_ov7670"]

        if (
            self.train
            and (not rec["is_neg"])
            and self.bank_cache
            and self.neg_paths
            and self.rng.random() < self.paste_prob
        ):
            bg = self.img_cache[self.neg_paths[int(self.rng.integers(len(self.neg_paths)))]]
            pl = self.bank_cache[int(self.rng.integers(len(self.bank_cache)))]
            frame_bgr, c_norm = paste_plate_on_bg(bg, pl, rng=self.rng, apply_sim=False)
            quads_out = c_norm[None, :, :]
            is_ov_out = False  # Always run GPU OV7670 simulation on synthetic composites
        else:
            img = self.img_cache[rec["img_path"]]
            h, w = img.shape[:2]

            if rec["is_neg"]:
                frame_bgr = cv2.flip(img, 1) if (self.train and self.rng.random() < 0.5) else img
                quads_out = np.zeros((0, 4, 2), dtype=np.float32)

            elif not self.train:
                frame_bgr = img
                quads_out = rec["quads"]

            else:
                primary_px = rec["quads"][0].copy()
                primary_px[:, 0] *= w
                primary_px[:, 1] *= h
                if rec["is_ov7670"]:
                    frame_bgr, c_norm = augment_real_ov7670_quad(img, primary_px, self.rng)
                else:
                    frame_bgr, c_norm = augment_quad_sample(img, primary_px, rng=self.rng, apply_sim=False)
                quads_out = c_norm[None, :, :]

        t_obj, t_reg = encode_targets(quads_out)
        gt_quad = quads_out[0] if len(quads_out) > 0 else np.zeros((4, 2), dtype=np.float32)
        return (
            bgr_to_u8_rgb_tensor(frame_bgr),
            torch.from_numpy(t_obj),
            torch.from_numpy(t_reg),
            torch.from_numpy(gt_quad),
            is_ov_out,
            rec["is_neg"],
            rec["img_path"].name,
        )


# ---------------------------------------------------------------------------
# 3. Loss, Decoding & Metrics
# ---------------------------------------------------------------------------
def compute_loss(pred: torch.Tensor, target_obj: torch.Tensor, target_reg: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    obj_logit = pred[:, 0:1]
    reg_pred = pred[:, 1:9]

    # CenterNet penalty-reduced focal loss
    p = torch.sigmoid(obj_logit)
    pos_peak = target_obj.eq(1.0).float()
    neg_weight = (1.0 - target_obj).pow(4) * (1.0 - pos_peak)

    pos_loss = -((1.0 - p).pow(2)) * F.logsigmoid(obj_logit) * pos_peak
    neg_loss = -(p.pow(2)) * F.logsigmoid(-obj_logit) * neg_weight
    num_peaks = pos_peak.sum().clamp(min=1.0)
    focal_loss = (pos_loss.sum() + neg_loss.sum()) / num_peaks

    # 3x3 neighborhood regression loss (g > 0.45 covers center + 8 neighbors)
    reg_mask = (target_obj > 0.45).float()
    num_reg = reg_mask.sum().clamp(min=1.0)
    reg_loss = (
        F.smooth_l1_loss(reg_pred, target_reg, beta=0.02, reduction="none") * reg_mask
    ).sum() / (num_reg * 8.0)

    total = focal_loss + 15.0 * reg_loss
    return total, float(focal_loss.item()), float(reg_loss.item())


def decode_top1(pred_single: np.ndarray) -> tuple[float, np.ndarray]:
    logits = pred_single[0]
    flat_idx = int(np.argmax(logits))
    gy, gx = divmod(flat_idx, GRID_W)
    conf = float(1.0 / (1.0 + math.exp(-float(logits[gy, gx]))))

    cell_cx = (gx + 0.5) / GRID_W
    cell_cy = (gy + 0.5) / GRID_H
    offs = pred_single[1:9, gy, gx]
    quad = np.stack([cell_cx + offs[0::2], cell_cy + offs[1::2]], axis=-1).astype(np.float32)
    return conf, np.clip(quad, 0.0, 1.0)


def quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    p1 = (q1 * np.array([640.0, 480.0], dtype=np.float32)).astype(np.float32)
    p2 = (q2 * np.array([640.0, 480.0], dtype=np.float32)).astype(np.float32)
    a1 = abs(cv2.contourArea(p1))
    a2 = abs(cv2.contourArea(p2))
    if a1 < 1.0 or a2 < 1.0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(p1, p2)
    union = a1 + a2 - inter
    return float(inter / max(union, 1e-6))


@torch.no_grad()
def evaluate(model: nn.Module, gpu_sim: GPUOV7670Simulator, loader: DataLoader, device: str, conf_thresh: float = 0.5):
    model.eval()
    stats = {
        "sim_err": [], "sim_iou": [], "sim_hits": 0, "sim_n": 0,
        "ov_err": [],  "ov_iou": [],  "ov_hits": 0,  "ov_n": 0,
        "neg_fp": 0,   "neg_n": 0,
    }
    vis_samples = []

    for imgs_u8, _, _, gt_quads, is_ov, is_neg, names in loader:
        imgs = gpu_sim(imgs_u8.to(device), is_ov, deterministic=True)
        preds = model(imgs).cpu().numpy()
        gt_np = gt_quads.numpy()
        imgs_np = imgs.cpu().numpy()

        for i in range(len(preds)):
            conf, pred_q = decode_top1(preds[i])
            ov_flag = bool(is_ov[i])
            neg_flag = bool(is_neg[i])

            if neg_flag:
                stats["neg_n"] += 1
                if conf >= conf_thresh:
                    stats["neg_fp"] += 1
                continue

            gt_q = gt_np[i]
            diff_px = (pred_q - gt_q) * np.array([640.0, 480.0], dtype=np.float32)
            err_px = float(np.linalg.norm(diff_px, axis=1).mean())
            iou = quad_iou(pred_q, gt_q)

            prefix = "ov" if ov_flag else "sim"
            stats[f"{prefix}_n"] += 1
            if conf >= conf_thresh:
                stats[f"{prefix}_hits"] += 1
            stats[f"{prefix}_err"].append(err_px)
            stats[f"{prefix}_iou"].append(iou)

            if ov_flag and len(vis_samples) < 12:
                vis_samples.append((imgs_np[i], gt_q, pred_q, conf, names[i]))

    def mean_or_zero(lst):
        return float(np.mean(lst)) if lst else 0.0

    return {
        "sim_recall": stats["sim_hits"] / max(stats["sim_n"], 1),
        "sim_iou": mean_or_zero(stats["sim_iou"]),
        "sim_err_px": mean_or_zero(stats["sim_err"]),
        "ov_recall": stats["ov_hits"] / max(stats["ov_n"], 1),
        "ov_iou": mean_or_zero(stats["ov_iou"]),
        "ov_err_px": mean_or_zero(stats["ov_err"]),
        "neg_fpr": stats["neg_fp"] / max(stats["neg_n"], 1),
        "counts": (stats["sim_n"], stats["ov_n"], stats["neg_n"]),
        "vis": vis_samples,
    }


def save_val_grid(vis_samples: list, out_path: Path):
    if not vis_samples:
        return
    tiles = []
    for img_chw, gt_q, pred_q, conf, name in vis_samples[:12]:
        bgr = cv2.cvtColor((img_chw.transpose(1, 2, 0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        gt_pts = (gt_q * np.array([IN_W, IN_H])).astype(np.int32)
        pr_pts = (pred_q * np.array([IN_W, IN_H])).astype(np.int32)
        cv2.polylines(bgr, [gt_pts], True, (0, 255, 0), 2, cv2.LINE_AA)   # Green = GT
        cv2.polylines(bgr, [pr_pts], True, (0, 0, 255), 2, cv2.LINE_AA)   # Red   = Pred
        cv2.putText(bgr, f"{name[:18]} c={conf:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(bgr)

    cols = 4
    rows = math.ceil(len(tiles) / cols)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((IN_H, IN_W, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_path), grid)


# ---------------------------------------------------------------------------
# 4. Training Loop
# ---------------------------------------------------------------------------
def main():
    cv2.setNumThreads(2)

    parser = argparse.ArgumentParser(description="Train FPGAPlateNet FP32 baseline on GTX 1070.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/fpga_platenet_v1"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--paste-prob", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Pre-loading dataset into RAM...")
    train_ds = PlateDataset(args.dataset_dir, "train", train=True, paste_prob=args.paste_prob)
    val_ds = PlateDataset(args.dataset_dir, "val", train=False, paste_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=False)

    gpu_sim = GPUOV7670Simulator().to(device)
    model = FPGAPlateNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FPGAPlateNet on {device} | Params: {n_params:,} (~{n_params / 1024:.1f} KB INT8)")
    print(f"Train samples/epoch: {len(train_ds)} | Val samples: {len(val_ds)}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tot_loss = tot_obj = tot_reg = 0.0

        for imgs_u8, t_obj, t_reg, _, is_ov, _, _ in train_loader:
            imgs = gpu_sim(imgs_u8.to(device), is_ov, deterministic=False)
            t_obj = t_obj.to(device)
            t_reg = t_reg.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(imgs)
            loss, l_obj, l_reg = compute_loss(pred, t_obj, t_reg)
            loss.backward()
            optimizer.step()

            tot_loss += loss.item()
            tot_obj += l_obj
            tot_reg += l_reg

        scheduler.step()
        if epoch % 10 == 0:
            gc.collect()

        dt = time.perf_counter() - t0
        n_b = max(len(train_loader), 1)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            m = evaluate(model, gpu_sim, val_loader, device)
            score = 0.55 * m["ov_iou"] + 0.45 * m["sim_iou"] - 0.15 * m["neg_fpr"]
            print(
                f"Ep {epoch:03d}/{args.epochs} ({dt:4.1f}s) | "
                f"loss={tot_loss/n_b:.3f} (obj={tot_obj/n_b:.3f}, reg={tot_reg/n_b:.3f}) | "
                f"Sim: IoU={m['sim_iou']:.3f} err={m['sim_err_px']:.1f}px rec={m['sim_recall']:.2f} | "
                f"OV7670: IoU={m['ov_iou']:.3f} err={m['ov_err_px']:.1f}px rec={m['ov_recall']:.2f} | "
                f"NegFPR={m['neg_fpr']:.2f}"
            )
            if score > best_score:
                best_score = score
                torch.save(
                    {"epoch": epoch, "model_state": model.state_dict(), "metrics": {k: v for k, v in m.items() if k != "vis"}},
                    args.out_dir / "best.pt",
                )
                save_val_grid(m["vis"], args.out_dir / "best_ov7670_val.jpg")
        else:
            print(f"Ep {epoch:03d}/{args.epochs} ({dt:4.1f}s) | loss={tot_loss/n_b:.3f}", end="\r")

    print(f"\nTraining complete. Best checkpoint -> {args.out_dir / 'best.pt'}")
    print(f"Inspect real OV7670 val predictions -> {args.out_dir / 'best_ov7670_val.jpg'} (Green=GT, Red=Pred)")


if __name__ == "__main__":
    main()