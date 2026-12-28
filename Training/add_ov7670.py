"""
Additively appends real OV7670 captures (positives + empty negatives) into an
existing, QA'd dataset_v1/ without touching phone/Roboflow labels or plate_bank/.
"""

from __future__ import annotations
import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from fast_plate_ocr import LicensePlateRecognizer

VALID_EXTS = {".png", ".jpg", ".jpeg"}
BATCH_SIZE = 16
CONF_THRESH = 0.35
EU_ASPECT_THRESHOLD = 2.9
MIN_OCR_CONF = 0.85
BATCH_RE = re.compile(r"^(ov7670_\d+)_\d+$", re.IGNORECASE)


def collect_images(folder: Path | None) -> list[Path]:
    if folder is None:
        return []
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)


def batch_key(path: Path) -> str:
    m = BATCH_RE.match(path.stem)
    return m.group(1).lower() if m else path.stem.lower()


def order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    return np.stack([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], axis=0)


def quad_aspect_ratio(corners: np.ndarray) -> float | None:
    if corners.shape != (4, 2) or np.any(np.all(corners == 0, axis=1)):
        return None
    tl, tr, br, bl = corners
    denom = np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
    if denom < 1e-3:
        return None
    return float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / denom)


def warp_for_ocr(img_bgr: np.ndarray, corners: np.ndarray, aspect: float) -> np.ndarray:
    h = 64
    w = int(np.clip(round(h * aspect), 96, 200))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    crop = cv2.warpPerspective(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(crop, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(crop, 1.5, blur, -0.5, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)


def parse_ocr(pred) -> tuple[str, float]:
    raw = pred.plate or ""
    text = raw.replace("_", "").strip()
    if not text or pred.char_probs is None:
        return "", 0.0
    probs = np.asarray(pred.char_probs, dtype=np.float32).flatten()
    if len(probs) == len(raw):
        non_pad = [p for ch, p in zip(raw, probs) if ch != "_"]
        probs = np.asarray(non_pad, dtype=np.float32) if non_pad else probs
    return text, float(probs.min()) if probs.size else 0.0


def load_existing_plates(csv_path: Path) -> tuple[set[str], set[str], set[str]]:
    train_plates, val_plates, existing_origs = set(), set(), set()
    if not csv_path.exists():
        return train_plates, val_plates, existing_origs
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing_origs.add(row["orig_name"])
            txt = row["plate_text"].strip()
            if len(txt) >= 4:
                if row["split"] == "val":
                    val_plates.add(txt)
                else:
                    train_plates.add(txt)
    return train_plates, val_plates, existing_origs


def label_ov7670_positives(
    img_paths: list[Path], model: YOLO, ocr: LicensePlateRecognizer, device: str
) -> tuple[list[dict], list[Path]]:
    records, missed = [], []
    for start in range(0, len(img_paths), BATCH_SIZE):
        batch = img_paths[start : start + BATCH_SIZE]
        results = model.predict(
            source=[str(p) for p in batch],
            imgsz=(480, 640),
            conf=CONF_THRESH,
            device=device,
            verbose=False,
        )

        entries, ocr_inputs, ocr_map = [], [], []
        for p, res in zip(batch, results):
            if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                missed.append(p)
                continue
            img_bgr = res.orig_img
            h, w = img_bgr.shape[:2]
            plates = []
            for corners, bconf in zip(res.keypoints.xy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                ordered = order_quad_tl_tr_br_bl(corners)
                aspect = quad_aspect_ratio(ordered)
                if aspect is None or aspect > EU_ASPECT_THRESHOLD:
                    continue
                plates.append({
                    "corners_norm": np.clip(ordered / np.array([w, h], dtype=np.float32), 0.0, 1.0),
                    "aspect": aspect,
                    "box_conf": float(bconf),
                    "ocr_rgb": warp_for_ocr(img_bgr, ordered, aspect),
                    "plate_text": "",
                    "min_char_conf": 0.0,
                })
            if not plates:
                missed.append(p)
                continue
            e_idx = len(entries)
            entries.append({"path": p, "batch": batch_key(p), "plates": plates})
            for p_idx, pl in enumerate(plates):
                ocr_inputs.append(pl.pop("ocr_rgb"))
                ocr_map.append((e_idx, p_idx))

        if ocr_inputs:
            preds = ocr.run(ocr_inputs, return_confidence=True)
            for (e_idx, p_idx), pred in zip(ocr_map, preds):
                text, conf = parse_ocr(pred)
                entries[e_idx]["plates"][p_idx]["plate_text"] = text
                entries[e_idx]["plates"][p_idx]["min_char_conf"] = conf

        records.extend(entries)
    return records, missed


def route_positives(
    records: list[dict],
    train_plates: set[str],
    val_plates: set[str],
    val_frac: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    # Group by 5-snap batch ID first so all snaps of a batch stay together
    batches: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        batches[r["batch"]].append(r)

    ov_train, ov_val, unseen = [], [], []
    for grp in batches.values():
        plates_in_batch = {
            pl["plate_text"] for r in grp for pl in r["plates"] if len(pl["plate_text"]) >= 4
        }
        if plates_in_batch & val_plates:
            ov_val.extend(grp)
        elif plates_in_batch & train_plates:
            ov_train.extend(grp)
        else:
            unseen.append(grp)

    rng = random.Random(seed)
    rng.shuffle(unseen)
    target_val = int(round(len(unseen) * val_frac))
    for i, grp in enumerate(unseen):
        (ov_val if i < target_val else ov_train).extend(grp)
    return ov_train, ov_val


def export_ov7670_positives(dataset_dir: Path, split: str, records: list[dict]) -> list[list]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for rec in records:
        src = rec["path"]
        stem = src.stem if src.stem.lower().startswith("ov7670_") else f"ov7670_{src.stem}"
        out_name = f"{stem}{src.suffix.lower()}"
        shutil.copy2(str(src), str(img_dir / out_name))

        lbl_lines = []
        for p_idx, pl in enumerate(rec["plates"]):
            coords = " ".join(f"{v:.6f}" for v in pl["corners_norm"].reshape(-1))
            lbl_lines.append(f"0 {coords}")
            needs_rev = pl["min_char_conf"] < MIN_OCR_CONF or len(pl["plate_text"]) < 4
            rows.append([
                split, out_name, "ov7670", src.name, p_idx,
                pl["plate_text"], f"{pl['min_char_conf']:.4f}",
                f"{pl['aspect']:.3f}", f"{pl['box_conf']:.4f}",
                "YES" if needs_rev else "NO",
            ])
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
    return rows


def export_ov7670_negatives(
    dataset_dir: Path, neg_paths: list[Path], val_frac: float, seed: int
) -> tuple[int, int]:
    if not neg_paths:
        return 0, 0
    batches: dict[str, list[Path]] = defaultdict(list)
    for p in neg_paths:
        batches[batch_key(p)].append(p)

    grp_list = list(batches.values())
    random.Random(seed).shuffle(grp_list)
    n_val_grps = max(1, int(round(len(grp_list) * val_frac))) if len(grp_list) > 1 else 0

    val_paths = [p for g in grp_list[:n_val_grps] for p in g]
    train_paths = [p for g in grp_list[n_val_grps:] for p in g]

    for split, subset in [("train", train_paths), ("val", val_paths)]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for src in subset:
            raw_stem = src.stem[7:] if src.stem.lower().startswith("ov7670_") else src.stem
            stem = f"ov7670_neg_{raw_stem}"
            shutil.copy2(str(src), str(img_dir / f"{stem}{src.suffix.lower()}"))
            (lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")

    return len(train_paths), len(val_paths)


def main():
    parser = argparse.ArgumentParser(description="Append real OV7670 positives & negatives into dataset_v1.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset_v1"))
    parser.add_argument("--ov7670-pos-dir", type=Path, required=True, help="Folder of 110 OV7670 plate PNGs")
    parser.add_argument("--ov7670-neg-dir", type=Path, default=None, help="Folder of 30 OV7670 empty PNGs")
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).resolve().parent / "license-plate-keypoint-detection/license_plate_keypoint.pt"
    )
    parser.add_argument("--val-frac", type=float, default=0.40, help="Fraction of unseen OV7670 batches for Val")
    parser.add_argument("--neg-val-frac", type=float, default=0.20, help="Fraction of OV7670 negative batches for Val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_path = args.dataset_dir / "metadata.csv"
    train_plates, val_plates, existing_origs = load_existing_plates(csv_path)

    pos_paths = [p for p in collect_images(args.ov7670_pos_dir) if p.name not in existing_origs]
    neg_paths = collect_images(args.ov7670_neg_dir)
    print(f"New OV7670 positives to label: {len(pos_paths)} | OV7670 negatives: {len(neg_paths)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))
    ocr = LicensePlateRecognizer("cct-s-v2-global-model")

    recs, missed = label_ov7670_positives(pos_paths, model, ocr, device)
    ov_train, ov_val = route_positives(recs, train_plates, val_plates, args.val_frac, args.seed)

    new_rows = []
    new_rows.extend(export_ov7670_positives(args.dataset_dir, "train", ov_train))
    new_rows.extend(export_ov7670_positives(args.dataset_dir, "val", ov_val))

    if new_rows:
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(new_rows)

    n_neg_tr, n_neg_val = export_ov7670_negatives(args.dataset_dir, neg_paths, args.neg_val_frac, args.seed)

    print(
        f"\nAppended to {args.dataset_dir}:\n"
        f"  OV7670 positives -> Train: {len(ov_train)}, Val: {len(ov_val)}\n"
        f"  OV7670 negatives -> Train: {n_neg_tr}, Val: {n_neg_val} (empty labels)\n"
        f"  Missed by YOLO:    {len(missed)}"
    )
    if missed:
        print("  Missed files:", ", ".join(p.name for p in missed[:15]))


if __name__ == "__main__":
    main()