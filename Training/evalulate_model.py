"""
End-to-end benchmark: FPGAPlateNet (best.pt) -> perspective warp on native 640x480
OV7670 val frames -> fast-plate-ocr vs. ground-truth metadata.csv plate text.
"""

from __future__ import annotations
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from fast_plate_ocr import LicensePlateRecognizer

from train_terrareader import FPGAPlateNet, decode_top1, IN_W, IN_H

def expand_quad(corners_px: np.ndarray, w: int, h: int, pad_x: float = 0.06, pad_y: float = 0.06) -> np.ndarray:
    """Expands a [TL, TR, BR, BL] quad outward along its perspective edges."""
    tl, tr, br, bl = corners_px.astype(np.float32)
    v_top = tr - tl
    v_bot = br - bl
    v_left = bl - tl
    v_right = br - tr

    out = np.stack([
        tl - pad_x * v_top   - pad_y * v_left,
        tr + pad_x * v_top   - pad_y * v_right,
        br + pad_x * v_bot   + pad_y * v_right,
        bl - pad_x * v_bot   + pad_y * v_left,
    ], axis=0)
    out[:, 0] = np.clip(out[:, 0], 0, w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    return out

def warp_plate(img_bgr: np.ndarray, corners_px: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners_px
    top_w = np.linalg.norm(tr - tl)
    bot_w = np.linalg.norm(br - bl)
    left_h = np.linalg.norm(bl - tl)
    right_h = np.linalg.norm(br - tr)
    aspect = float((top_w + bot_w) / max(left_h + right_h, 1e-3))
    h = 64
    w = int(np.clip(round(h * aspect), 96, 200))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst)
    crop = cv2.warpPerspective(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(crop, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(crop, 1.5, blur, -0.5, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)


def main():
    dataset_dir = Path("dataset_v1")
    ckpt_path = Path("runs/fpga_platenet_v1/best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FPGAPlateNet().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded {ckpt_path} (best epoch: {ckpt['epoch']})")

    ocr = LicensePlateRecognizer("cct-s-v2-global-model")

    # Collect ground-truth OV7670 val rows from metadata.csv
    gt_rows = []
    with (dataset_dir / "metadata.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val" and row["source"] == "ov7670":
                gt_rows.append(row)

    exact = 0
    within_1 = 0
    total = 0

    for row in gt_rows:
        img_path = dataset_dir / "images" / "val" / row["out_name"]
        gt_text = row["plate_text"].strip().upper()
        if not img_path.exists() or not gt_text:
            continue

        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]
        inp = cv2.resize(img_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        inp_rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(inp_rgb.transpose(2, 0, 1))[None].to(device)

        with torch.no_grad():
            pred = model(x)[0].cpu().numpy()

        conf, quad_norm = decode_top1(pred)
        quad_px = quad_norm * np.array([w, h], dtype=np.float32)

        quad_px = expand_quad(quad_px, w, h, pad_x=0.06, pad_y=0.06)
        crop_rgb = warp_plate(img_bgr, quad_px)
        res = ocr.run([crop_rgb], return_confidence=True)[0]
        pred_text = (res.plate or "").replace("_", "").strip().upper()

        total += 1
        mismatches = sum(a != b for a, b in zip(gt_text, pred_text)) + abs(len(gt_text) - len(pred_text))
        if pred_text == gt_text:
            exact += 1
        if mismatches <= 1:
            within_1 += 1

        status = "OK " if pred_text == gt_text else "ERR"
        print(f"  [{status}] {row['out_name']:22s} | det={conf:.2f} | GT={gt_text:8s} -> Pred={pred_text:8s}")

    print(f"\nOV7670 Val End-to-End OCR: Exact={exact}/{total} ({100*exact/max(total,1):.1f}%) | <=1 char err={within_1}/{total} ({100*within_1/max(total,1):.1f}%)")


if __name__ == "__main__":
    main()