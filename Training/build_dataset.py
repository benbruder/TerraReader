"""
Batch 4-corner auto-labeler, leak-free Train/Val splitter, plate_bank extractor,
and QA contact-sheet generator for FPGAPlateNet.

Label format (one line per plate in labels/{split}/{stem}.txt):
    0 x0 y0 x1 y1 x2 y2 x3 y3
where corners are normalized [0, 1] in [TL, TR, BR, BL] order (tight inner quad).
"""

from __future__ import annotations
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from fast_plate_ocr import LicensePlateRecognizer

VALID_EXTS = {".jpg", ".jpeg", ".png"}
BATCH_SIZE = 16
CONF_THRESH = 0.35
EU_ASPECT_THRESHOLD = 2.9
MIN_OCR_CONF = 0.85

# Corner colors (BGR): TL=Red, TR=Green, BR=Blue, BL=Yellow
CORNER_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]


def collect_images(folder: Path | None) -> list[Path]:
    if folder is None:
        return []
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    )


def order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Guarantees consistent [TL, TR, BR, BL] ordering."""
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0)


def quad_aspect_ratio(corners: np.ndarray) -> float | None:
    if corners.shape != (4, 2) or np.any(np.all(corners == 0, axis=1)):
        return None
    tl, tr, br, bl = corners
    top_w = np.linalg.norm(tr - tl)
    bot_w = np.linalg.norm(br - bl)
    left_h = np.linalg.norm(bl - tl)
    right_h = np.linalg.norm(br - tr)
    denom = left_h + right_h
    if denom < 1e-3:
        return None
    return float((top_w + bot_w) / denom)


def warp_plate_bicubic(img_bgr: np.ndarray, corners: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      crop_bgr:   Clean rectified BGR crop (saved to plate_bank/)
      ocr_rgb:    Unsharp-masked RGB crop (fed to fast-plate-ocr)
    """
    h = 64
    w = int(np.clip(round(h * aspect), 96, 200))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    crop_bgr = cv2.warpPerspective(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC)

    blur = cv2.GaussianBlur(crop_bgr, (0, 0), sigmaX=1.0)
    sharp_bgr = cv2.addWeighted(crop_bgr, 1.5, blur, -0.5, 0)
    ocr_rgb = cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2RGB)
    return crop_bgr, ocr_rgb


def parse_ocr(pred) -> tuple[str, float]:
    raw = pred.plate or ""
    text = raw.replace("_", "").strip()
    if not text or pred.char_probs is None:
        return "", 0.0
    probs = np.asarray(pred.char_probs, dtype=np.float32).flatten()
    if len(probs) == len(raw):
        non_pad = [p for ch, p in zip(raw, probs) if ch != "_"]
        probs = np.asarray(non_pad, dtype=np.float32) if non_pad else probs
    if probs.size == 0:
        return text, 0.0
    return text, float(probs.min())


def run_detection_pass(
    img_paths: list[Path],
    source_tag: str,
    model: YOLO,
    ocr: LicensePlateRecognizer,
    device: str,
) -> list[dict]:
    """Runs batched YOLO + OCR on a list of images and returns structured records."""
    records = []
    skipped = 0

    for start in range(0, len(img_paths), BATCH_SIZE):
        batch = img_paths[start : start + BATCH_SIZE]
        results = model.predict(
            source=[str(p) for p in batch],
            imgsz=640,
            conf=CONF_THRESH,
            device=device,
            verbose=False,
        )

        batch_entries = []
        ocr_inputs = []
        ocr_map = []  # (entry_idx, plate_idx)

        for img_path, res in zip(batch, results):
            if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                skipped += 1
                continue

            img_bgr = res.orig_img
            h, w = img_bgr.shape[:2]
            kpts_xy = res.keypoints.xy.cpu().numpy()
            box_confs = res.boxes.conf.cpu().numpy()

            plates = []
            for corners, bconf in zip(kpts_xy, box_confs):
                ordered = order_quad_tl_tr_br_bl(corners)
                aspect = quad_aspect_ratio(ordered)
                if aspect is None or aspect > EU_ASPECT_THRESHOLD:
                    continue
                crop_bgr, ocr_rgb = warp_plate_bicubic(img_bgr, ordered, aspect)
                plates.append({
                    "corners_px": ordered,
                    "corners_norm": np.clip(ordered / np.array([w, h], dtype=np.float32), 0.0, 1.0),
                    "aspect": aspect,
                    "box_conf": float(bconf),
                    "crop_bgr": crop_bgr,
                    "plate_text": "",
                    "min_char_conf": 0.0,
                })

            if not plates:
                skipped += 1
                continue

            entry_idx = len(batch_entries)
            batch_entries.append({
                "path": img_path,
                "source": source_tag,
                "width": w,
                "height": h,
                "plates": plates,
            })
            for p_idx, pl in enumerate(plates):
                ocr_inputs.append(cv2.cvtColor(
                    cv2.addWeighted(pl["crop_bgr"], 1.5, cv2.GaussianBlur(pl["crop_bgr"], (0, 0), 1.0), -0.5, 0),
                    cv2.COLOR_BGR2RGB,
                ))
                ocr_map.append((entry_idx, p_idx))

        if ocr_inputs:
            preds = ocr.run(ocr_inputs, return_confidence=True)
            for (e_idx, p_idx), pred in zip(ocr_map, preds):
                text, min_conf = parse_ocr(pred)
                batch_entries[e_idx]["plates"][p_idx]["plate_text"] = text
                batch_entries[e_idx]["plates"][p_idx]["min_char_conf"] = min_conf

        records.extend(batch_entries)
        done = min(start + BATCH_SIZE, len(img_paths))
        print(f"[{source_tag}] {done}/{len(img_paths)} | Labeled: {len(records)} | Skipped: {skipped}", end="\r")

    print()
    return records


def split_phone_leak_free(phone_records: list[dict], val_target: int, seed: int) -> tuple[list[dict], list[dict]]:
    """
    Splits phone records into Train and Val grouped by primary plate OCR string
    so the same physical vehicle never appears in both splits.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in phone_records:
        # Use highest-confidence plate text as group key; fallback to filename if unreadable
        best_plate = max(rec["plates"], key=lambda p: p["box_conf"])
        key = best_plate["plate_text"] if len(best_plate["plate_text"]) >= 4 else f"__uniq_{rec['path'].stem}"
        groups[key].append(rec)

    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)

    val_recs, train_recs = [], []
    for grp in group_list:
        if len(val_recs) < val_target and (len(val_recs) + len(grp) <= val_target + 3):
            val_recs.extend(grp)
        else:
            train_recs.extend(grp)

    return train_recs, val_recs


def make_qa_tile(rec: dict, tile_w: int = 320, tile_h: int = 230) -> np.ndarray:
    """Renders zoomed ROI with colored 4-corner polygon + rectified strip + OCR metadata."""
    img = cv2.imread(str(rec["path"]))
    h, w = img.shape[:2]
    primary = max(rec["plates"], key=lambda p: p["box_conf"])
    corners = primary["corners_px"]

    # Zoom around plate with 65% context margin so dealer frames & borders are clearly visible
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    pw, ph = max(x1 - x0, 10.0), max(y1 - y0, 10.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w = max(pw * 1.15, ph * 2.2)
    half_h = half_w * (130.0 / tile_w)

    rx0 = int(max(0, cx - half_w))
    ry0 = int(max(0, cy - half_h))
    rx1 = int(min(w, cx + half_w))
    ry1 = int(min(h, cy + half_h))

    roi = img[ry0:ry1, rx0:rx1].copy()
    if roi.size == 0:
        roi = img.copy()
        rx0, ry0 = 0, 0

    rh, rw = roi.shape[:2]
    roi_view_h = 130
    sx, sy = tile_w / max(rw, 1), roi_view_h / max(rh, 1)
    roi_res = cv2.resize(roi, (tile_w, roi_view_h), interpolation=cv2.INTER_AREA)

    # Draw polygon + color-coded corners on zoomed ROI
    pts_scaled = np.stack([(corners[:, 0] - rx0) * sx, (corners[:, 1] - ry0) * sy], axis=-1).astype(np.int32)
    cv2.polylines(roi_res, [pts_scaled], isClosed=True, color=(0, 255, 255), thickness=1, lineType=cv2.LINE_AA)
    for pt, col in zip(pts_scaled, CORNER_COLORS):
        cv2.circle(roi_res, tuple(pt), 4, col, -1)

    # Rectified strip preview below ROI
    strip_h = 64
    strip = cv2.resize(primary["crop_bgr"], (160, strip_h), interpolation=cv2.INTER_AREA)
    strip_bar = np.full((strip_h, tile_w, 3), 25, dtype=np.uint8)
    strip_bar[:, 8:168] = strip

    # Text info panel next to rectified strip
    needs_review = primary["min_char_conf"] < MIN_OCR_CONF or len(primary["plate_text"]) < 4
    flag_col = (0, 80, 255) if needs_review else (80, 220, 80)
    cv2.putText(strip_bar, primary["plate_text"] or "NO_OCR", (176, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, flag_col, 2)
    cv2.putText(strip_bar, f"c:{primary['min_char_conf']:.2f} ar:{primary['aspect']:.2f}", (176, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1)
    if needs_review:
        cv2.putText(strip_bar, "REVIEW", (176, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 80, 255), 1)

    # Top header with filename & source
    header_h = tile_h - roi_view_h - strip_h
    header = np.full((header_h, tile_w, 3), 15, dtype=np.uint8)
    name_str = f"[{rec['source']}] {rec['out_name']}"[:38]
    cv2.putText(header, name_str, (6, header_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1)

    tile = np.vstack([header, roi_res, strip_bar])
    border_col = (0, 60, 220) if needs_review else (60, 60, 60)
    cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), border_col, 2)
    return tile


def write_qa_sheets(records: list[dict], qa_dir: Path, split_name: str, cols: int = 5, rows: int = 5):
    qa_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    # Sort flagged/uncertain items first so you see potential problems on sheet 00
    ordered = sorted(
        records,
        key=lambda r: min(p["min_char_conf"] for p in r["plates"]),
    )

    for s_idx in range(0, len(ordered), per_sheet):
        chunk = ordered[s_idx : s_idx + per_sheet]
        tiles = [make_qa_tile(r) for r in chunk]
        th, tw = tiles[0].shape[:2]
        while len(tiles) < per_sheet:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))

        grid_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
        sheet = np.vstack(grid_rows)
        out_path = qa_dir / f"qa_{split_name}_{s_idx // per_sheet:02d}.jpg"
        cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def export_split(
    records: list[dict],
    split_name: str,
    out_dir: Path,
    csv_rows: list[list],
    save_plate_bank: bool,
):
    img_dir = out_dir / "images" / split_name
    lbl_dir = out_dir / "labels" / split_name
    bank_dir = out_dir / "plate_bank"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if save_plate_bank:
        bank_dir.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records):
        stem = f"{rec['source']}_{idx:04d}"
        ext = rec["path"].suffix.lower()
        out_name = f"{stem}{ext}"
        rec["out_name"] = out_name

        # Copy image untouched
        shutil.copy2(str(rec["path"]), str(img_dir / out_name))

        # Write tight 4-corner normalized label file
        lbl_lines = []
        for p_idx, pl in enumerate(rec["plates"]):
            coords = " ".join(f"{v:.6f}" for v in pl["corners_norm"].reshape(-1))
            lbl_lines.append(f"0 {coords}")

            if save_plate_bank:
                bank_name = f"{stem}_p{p_idx}_{pl['plate_text'] or 'UNK'}.png"
                cv2.imwrite(str(bank_dir / bank_name), pl["crop_bgr"])

            needs_review = pl["min_char_conf"] < MIN_OCR_CONF or len(pl["plate_text"]) < 4
            csv_rows.append([
                split_name,
                out_name,
                rec["source"],
                str(rec["path"].name),
                p_idx,
                pl["plate_text"],
                f"{pl['min_char_conf']:.4f}",
                f"{pl['aspect']:.3f}",
                f"{pl['box_conf']:.4f}",
                "YES" if needs_review else "NO",
            ])

        (lbl_dir / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build 4-corner US plate dataset + plate_bank + QA sheets.")
    parser.add_argument("--phone-dir", type=Path, required=True, help="Folder of personal phone photos (~277)")
    parser.add_argument("--roboflow-dir", type=Path, default=None, help="Folder of filtered Roboflow US photos (~240)")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset_v1"), help="Output dataset directory")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "license-plate-keypoint-detection/license_plate_keypoint.pt",
        help="Path to license_plate_keypoint.pt",
    )
    parser.add_argument("--val-count", type=int, default=65, help="Target number of phone photos for Validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"YOLO model not found: {args.model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model.name} on {device} + fast-plate-ocr (cct-s-v2-global-model)...")
    model = YOLO(str(args.model))
    ocr = LicensePlateRecognizer("cct-s-v2-global-model")

    phone_imgs = collect_images(args.phone_dir)
    rf_imgs = collect_images(args.roboflow_dir)
    print(f"Found {len(phone_imgs)} phone images and {len(rf_imgs)} Roboflow images.")

    phone_recs = run_detection_pass(phone_imgs, "phone", model, ocr, device)
    rf_recs = run_detection_pass(rf_imgs, "rf", model, ocr, device) if rf_imgs else []

    phone_train, phone_val = split_phone_leak_free(phone_recs, val_target=args.val_count, seed=args.seed)
    train_recs = phone_train + rf_recs
    val_recs = phone_val

    csv_rows = []
    export_split(train_recs, "train", args.out_dir, csv_rows, save_plate_bank=True)
    export_split(val_recs, "val", args.out_dir, csv_rows, save_plate_bank=False)

    csv_path = args.out_dir / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split", "out_name", "source", "orig_name", "plate_idx",
            "plate_text", "min_char_conf", "aspect_ratio", "box_conf", "needs_review",
        ])
        writer.writerows(csv_rows)

    qa_dir = args.out_dir / "qa_sheets"
    print("Rendering QA contact sheets (lowest OCR confidence sorted first)...")
    write_qa_sheets(train_recs, qa_dir, "train", cols=5, rows=5)
    write_qa_sheets(val_recs, qa_dir, "val", cols=5, rows=5)

    n_bank = len(list((args.out_dir / "plate_bank").glob("*.png")))
    n_review = sum(1 for r in csv_rows if r[-1] == "YES")
    print(
        f"\nDone -> {args.out_dir}\n"
        f"  Train images: {len(train_recs)} ({len(phone_train)} phone + {len(rf_recs)} Roboflow)\n"
        f"  Val images:   {len(val_recs)} (phone only, grouped by plate)\n"
        f"  plate_bank/:  {n_bank} Train-only rectified crops\n"
        f"  Flagged for review in metadata.csv: {n_review}\n"
        f"  QA sheets saved in: {qa_dir}"
    )


if __name__ == "__main__":
    main()