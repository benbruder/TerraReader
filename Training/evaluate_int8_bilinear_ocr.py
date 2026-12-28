"""
End-to-end hardware-accurate benchmark:
  Bit-exact INT8 FPGAPlateNet -> >>>4 padded corners -> >>13 bilinear 128x64 RGB565 crop
  -> fast-plate-ocr (single-frame + 5-snap burst majority vote).
"""

from __future__ import annotations
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

from qat_export import load_integer_model, pure_int8_forward
from train_terrareader import decode_top1, IN_W, IN_H

CROP_W, CROP_H = 128, 64
BATCH_RE = re.compile(r"^(ov7670_\d+)_\d+$", re.IGNORECASE)


def expand_quad_hw(corners_i32: np.ndarray, w: int = 640, h: int = 480) -> np.ndarray:
    """Hardware-exact 1/16 (6.25%, >>> 4) outward quad expansion using pure integer math."""
    tl, tr, br, bl = corners_i32.astype(np.int32)
    v_top = tr - tl
    v_bot = br - bl
    v_left = bl - tl
    v_right = br - tr

    out = np.stack([
        tl - (v_top >> 4) - (v_left >> 4),
        tr + (v_top >> 4) - (v_right >> 4),
        br + (v_bot >> 4) + (v_right >> 4),
        bl - (v_bot >> 4) + (v_left >> 4),
    ], axis=0)
    out[:, 0] = np.clip(out[:, 0], 0, w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    return out


def bilinear_crop_128x64_hw(img_bgr_640x480: np.ndarray, corners_i32: np.ndarray) -> np.ndarray:
    """
    Bit-exact Verilog bilinear quad warp + 4-bit 2x2 bilinear pixel interpolation.
    Zero dividers; matches RGB565 fixed-point hardware (>> 8 final shift).
    """
    h, w = img_bgr_640x480.shape[:2]
    tl, tr, br, bl = corners_i32.astype(np.int32)

    xs = np.arange(CROP_W, dtype=np.int32)[None, :]  # [1, 128]
    ys = np.arange(CROP_H, dtype=np.int32)[:, None]  # [64, 1]

    top_x = (tl[0] << 7) + xs * (tr[0] - tl[0])
    bot_x = (bl[0] << 7) + xs * (br[0] - bl[0])
    x_q13 = np.clip((top_x << 6) + ys * (bot_x - top_x), 0, (w - 1) << 13)

    top_y = (tl[1] << 7) + xs * (tr[1] - tl[1])
    bot_y = (bl[1] << 7) + xs * (br[1] - bl[1])
    y_q13 = np.clip((top_y << 6) + ys * (bot_y - top_y), 0, (h - 1) << 13)

    x0 = x_q13 >> 13
    y0 = y_q13 >> 13
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = ((x_q13 >> 9) & 15)[..., None]  # 0..15
    wy = ((y_q13 >> 9) & 15)[..., None]  # 0..15

    p00 = img_bgr_640x480[y0, x0].astype(np.int32)
    p01 = img_bgr_640x480[y0, x1].astype(np.int32)
    p10 = img_bgr_640x480[y1, x0].astype(np.int32)
    p11 = img_bgr_640x480[y1, x1].astype(np.int32)

    top = p00 * (16 - wx) + p01 * wx
    bot = p10 * (16 - wx) + p11 * wx
    out = (top * (16 - wy) + bot * wy + 128) >> 8
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    dataset_dir = Path("dataset_v1")
    export_dir = Path("runs/fpga_platenet_qat/export")
    layers = load_integer_model(export_dir)
    ocr = LicensePlateRecognizer("cct-s-v2-global-model")

    gt_rows = []
    with (dataset_dir / "metadata.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val" and row["source"] == "ov7670":
                gt_rows.append(row)

    exact = within_1 = total = 0
    burst_preds: dict[str, list[tuple[str, str]]] = defaultdict(list)
    tiles = []

    for row in gt_rows:
        img_path = dataset_dir / "images" / "val" / row["out_name"]
        gt_text = row["plate_text"].strip().upper()
        if not img_path.exists() or not gt_text:
            continue

        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]
        img_320 = cv2.resize(img_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        img_u8_chw = np.ascontiguousarray(cv2.cvtColor(img_320, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))

        pred_f = pure_int8_forward(img_u8_chw, layers)
        conf, quad_norm = decode_top1(pred_f)
        quad_px = np.round(quad_norm * np.array([w, h], dtype=np.float32)).astype(np.int32)
        quad_pad = expand_quad_hw(quad_px, w, h)

        crop_bgr = bilinear_crop_128x64_hw(img_bgr, quad_pad)
        blur = cv2.GaussianBlur(crop_bgr, (0, 0), sigmaX=1.0)
        sharp = cv2.addWeighted(crop_bgr, 1.5, blur, -0.5, 0)
        crop_rgb = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)

        res = ocr.run([crop_rgb], return_confidence=True)[0]
        pred_text = (res.plate or "").replace("_", "").strip().upper()

        total += 1
        mismatches = sum(a != b for a, b in zip(gt_text, pred_text)) + abs(len(gt_text) - len(pred_text))
        if pred_text == gt_text:
            exact += 1
        if mismatches <= 1:
            within_1 += 1

        m_batch = BATCH_RE.match(img_path.stem)
        if m_batch:
            burst_preds[m_batch.group(1)].append((gt_text, pred_text))

        status = "OK " if pred_text == gt_text else "ERR"
        print(f"  [{status}] {row['out_name']:22s} | det={conf:.2f} | GT={gt_text:8s} -> Pred={pred_text:8s}")

        # Build visual inspection tile
        tile = cv2.copyMakeBorder(crop_bgr, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        col = (80, 230, 80) if pred_text == gt_text else (60, 80, 255)
        cv2.putText(tile, f"{pred_text or 'NONE'} ({gt_text})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
        tiles.append(tile)

    print(
        f"\nINT8 + Bilinear 128x64 Single-Frame OCR: "
        f"Exact={exact}/{total} ({100*exact/max(total,1):.1f}%) | "
        f"<=1 char err={within_1}/{total} ({100*within_1/max(total,1):.1f}%)"
    )

    if burst_preds:
        b_ok = 0
        print("\n5-Snap Burst Majority Vote:")
        for b_id, pairs in sorted(burst_preds.items()):
            gt = pairs[0][0]
            vote = Counter(p for _, p in pairs).most_common(1)[0][0]
            ok = vote == gt
            b_ok += int(ok)
            print(f"  [{'OK ' if ok else 'ERR'}] {b_id}: GT={gt:8s} -> Vote={vote:8s} ({sum(p==vote for _,p in pairs)}/{len(pairs)})")
        print(f"Burst Majority Accuracy: {b_ok}/{len(burst_preds)} ({100*b_ok/len(burst_preds):.1f}%)")

    if tiles:
        cols = 5
        rows = math.ceil(len(tiles) / cols)
        th, tw = tiles[0].shape[:2]
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        out_img = Path("runs/fpga_platenet_qat/int8_bilinear_crops.jpg")
        cv2.imwrite(str(out_img), grid)
        print(f"\nSaved visual crop grid -> {out_img}")


if __name__ == "__main__":
    main()