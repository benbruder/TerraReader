"""
Interactive 4-corner QA, live OCR re-check, and manual OCR editor for dataset_v1/.
- Locks zoom/pan while dragging corners; updates viewport only on mouse release
- Clickable 'Re-run OCR [O]' button after corner adjustments
- Clickable 'Edit OCR [E]' button (or press E) to type/fix plate text inline
- Scales dynamically with window resizing and maximizing (WINDOW_NORMAL)
- Persists corner edits to labels/{split}/{stem}.txt, updates plate_bank/ crops
  and filenames, and writes updated OCR text/confidence back to metadata.csv
"""

from __future__ import annotations
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

# Corner colors (BGR): TL=Red, TR=Green, BR=Blue, BL=Yellow
CORNER_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
CORNER_NAMES = ["TL", "TR", "BR", "BL"]
MIN_OCR_CONF = 0.85


def load_queue(dataset_dir: Path, split_filter: str, flagged_only: bool, done_set: set[str]) -> list[dict]:
    csv_path = dataset_dir / "metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {dataset_dir}")

    grouped: dict[tuple[str, str], dict] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split_filter != "all" and split != split_filter:
                continue
            out_name = row["out_name"]
            key = (split, out_name)
            conf = float(row["min_char_conf"])
            needs_rev = row["needs_review"] == "YES"

            if key not in grouped:
                grouped[key] = {
                    "split": split,
                    "out_name": out_name,
                    "stem": Path(out_name).stem,
                    "source": row["source"],
                    "plate_text": row["plate_text"],
                    "min_conf": conf,
                    "needs_review": needs_rev,
                }
            else:
                grouped[key]["min_conf"] = min(grouped[key]["min_conf"], conf)
                grouped[key]["needs_review"] = grouped[key]["needs_review"] or needs_rev

    items = []
    for rec in grouped.values():
        img_path = dataset_dir / "images" / rec["split"] / rec["out_name"]
        lbl_path = dataset_dir / "labels" / rec["split"] / f"{rec['stem']}.txt"
        if not img_path.exists() or not lbl_path.exists():
            continue
        if flagged_only and not rec["needs_review"]:
            continue
        if f"{rec['split']}/{rec['out_name']}" in done_set:
            continue
        rec["img_path"] = img_path
        rec["lbl_path"] = lbl_path
        items.append(rec)

    items.sort(key=lambda r: (not r["needs_review"], r["min_conf"], r["split"] != "val"))
    return items


def read_labels(lbl_path: Path, w: int, h: int) -> list[np.ndarray]:
    quads = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 9:
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(4, 2)
            coords[:, 0] *= w
            coords[:, 1] *= h
            quads.append(coords)
    return quads


def write_labels(lbl_path: Path, quads: list[np.ndarray], w: int, h: int) -> None:
    lines = []
    for q in quads:
        norm = np.clip(q / np.array([w, h], dtype=np.float32), 0.0, 1.0)
        coords = " ".join(f"{v:.6f}" for v in norm.reshape(-1))
        lines.append(f"0 {coords}")
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def warp_preview(img_bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    top_w = np.linalg.norm(tr - tl)
    bot_w = np.linalg.norm(br - bl)
    left_h = np.linalg.norm(bl - tl)
    right_h = np.linalg.norm(br - tr)
    aspect = float((top_w + bot_w) / max(left_h + right_h, 1e-3))
    h = 64
    w = int(np.clip(round(h * aspect), 96, 200))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC)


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


def update_plate_bank(
    dataset_dir: Path,
    rec: dict,
    img_bgr: np.ndarray,
    quads: list[np.ndarray],
    active_quad: int,
    plate_text: str,
    corners_changed: bool,
) -> None:
    if rec["split"] != "train" or rec["source"] == "ov7670":
        return
    bank_dir = dataset_dir / "plate_bank"
    if not bank_dir.exists():
        return

    for p_idx, q in enumerate(quads):
        matches = list(bank_dir.glob(f"{rec['stem']}_p{p_idx}_*.png"))
        if p_idx == active_quad:
            target = bank_dir / f"{rec['stem']}_p{p_idx}_{plate_text or 'UNK'}.png"
            if corners_changed or not matches:
                crop = warp_preview(img_bgr, q)
                cv2.imwrite(str(target), crop)
                for old in matches:
                    if old != target:
                        old.unlink(missing_ok=True)
            else:
                if matches[0] != target:
                    matches[0].rename(target)
        elif corners_changed:
            crop = warp_preview(img_bgr, q)
            out_p = matches[0] if matches else (bank_dir / f"{rec['stem']}_p{p_idx}_UNK.png")
            cv2.imwrite(str(out_p), crop)


def update_metadata_csv(
    dataset_dir: Path,
    rec: dict,
    plate_idx: int,
    plate_text: str,
    min_conf: float,
    manually_verified: bool,
) -> None:
    csv_path = dataset_dir / "metadata.csv"
    if not csv_path.exists():
        return

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames:
        return

    updated = False
    for row in rows:
        if (
            row["split"] == rec["split"]
            and row["out_name"] == rec["out_name"]
            and int(row["plate_idx"]) == plate_idx
        ):
            row["plate_text"] = plate_text
            row["min_char_conf"] = f"{min_conf:.4f}"
            needs_rev = (not manually_verified) and (min_conf < MIN_OCR_CONF or len(plate_text) < 4)
            row["needs_review"] = "YES" if needs_rev else "NO"
            updated = True

    if updated:
        tmp_path = csv_path.with_suffix(".csv.tmp")
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        tmp_path.replace(csv_path)


def quarantine_item(dataset_dir: Path, rec: dict) -> None:
    rej_img_dir = dataset_dir / "_rejected" / "images" / rec["split"]
    rej_lbl_dir = dataset_dir / "_rejected" / "labels" / rec["split"]
    rej_bank_dir = dataset_dir / "_rejected" / "plate_bank"
    rej_img_dir.mkdir(parents=True, exist_ok=True)
    rej_lbl_dir.mkdir(parents=True, exist_ok=True)

    shutil.move(str(rec["img_path"]), str(rej_img_dir / rec["out_name"]))
    shutil.move(str(rec["lbl_path"]), str(rej_lbl_dir / f"{rec['stem']}.txt"))

    bank_dir = dataset_dir / "plate_bank"
    if bank_dir.exists():
        for bp in bank_dir.glob(f"{rec['stem']}_p*.png"):
            rej_bank_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(bp), str(rej_bank_dir / bp.name))


class InteractiveQA:
    def __init__(self, dataset_dir: Path, queue: list[dict], done_file: Path):
        self.dataset_dir = dataset_dir
        self.queue = queue
        self.done_file = done_file
        self.win_name = "FPGAPlateNet Interactive QA"

        self.idx = 0
        self.zoomed = True
        self.dragging: tuple[int, int] | None = None
        self.active_quad = 0
        self.corners_modified = False
        self.ocr_modified = False
        self.ocr_manual = False

        # Dynamic window geometry
        self.win_w = 1140
        self.win_h = 680
        self.view_w = 820
        self.side_w = 320
        self.ui_scale = 1.0

        # Locked viewport crop (updates on load, zoom toggle, reset, or mouse-up)
        self.locked_crop: tuple[int, int, int, int] = (0, 0, 1, 1)
        self.view_transform = (0, 0, 1.0, 0, 0)

        # Live OCR + Manual Edit state
        self.ocr_model = None
        self.ocr_dirty = False
        self.ocr_busy = False
        self.editing_ocr = False
        self.edit_buffer = ""
        self.ocr_btn_rect: tuple[int, int, int, int] | None = None
        self.edit_btn_rect: tuple[int, int, int, int] | None = None
        self.curr_ocr_text = ""
        self.curr_ocr_conf = 0.0
        self.prev_ocr_text: str | None = None
        self.prev_ocr_conf: float | None = None

        self.img: np.ndarray | None = None
        self.quads: list[np.ndarray] = []
        self.orig_quads: list[np.ndarray] = []

    def sync_window_size(self) -> None:
        try:
            _, _, w, h = cv2.getWindowImageRect(self.win_name)
        except cv2.error:
            return
        if w > 100 and h > 100:
            self.win_w = max(w, 800)
            self.win_h = max(h, 540)
        self.side_w = int(np.clip(round(self.win_w * 0.28), 300, 460))
        self.view_w = max(self.win_w - self.side_w, 400)
        self.ui_scale = float(np.clip(min(self.side_w / 320.0, self.win_h / 680.0), 0.9, 1.45))

    def load_current(self) -> bool:
        if self.idx < 0 or self.idx >= len(self.queue):
            return False
        rec = self.queue[self.idx]
        self.img = cv2.imread(str(rec["img_path"]))
        h, w = self.img.shape[:2]
        self.quads = read_labels(rec["lbl_path"], w, h)
        self.orig_quads = [q.copy() for q in self.quads]
        self.active_quad = 0
        self.corners_modified = False
        self.ocr_modified = False
        self.ocr_manual = False
        self.dragging = None

        self.curr_ocr_text = rec["plate_text"]
        self.curr_ocr_conf = rec["min_conf"]
        self.prev_ocr_text = None
        self.prev_ocr_conf = None
        self.ocr_dirty = False
        self.editing_ocr = False
        self.edit_buffer = ""
        self.ocr_btn_rect = None
        self.edit_btn_rect = None

        self.update_crop()
        return True

    def compute_crop(self) -> tuple[int, int, int, int]:
        h, w = self.img.shape[:2]
        if (not self.zoomed) or (not self.quads):
            return 0, 0, w, h
        q = self.quads[self.active_quad]
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        pw, ph = max(x1 - x0, 20.0), max(y1 - y0, 20.0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half_w = max(pw * 1.4, ph * 2.6)
        half_h = half_w * (self.win_h / max(self.view_w, 1))
        rx0 = int(max(0, cx - half_w))
        ry0 = int(max(0, cy - half_h))
        rx1 = int(min(w, cx + half_w))
        ry1 = int(min(h, cy + half_h))
        return rx0, ry0, max(rx1, rx0 + 10), max(ry1, ry0 + 10)

    def update_crop(self) -> None:
        if self.img is not None:
            self.locked_crop = self.compute_crop()

    def img_to_screen(self, pt: np.ndarray) -> tuple[int, int]:
        rx0, ry0, s, ox, oy = self.view_transform
        return int(round(ox + (pt[0] - rx0) * s)), int(round(oy + (pt[1] - ry0) * s))

    def screen_to_img(self, mx: int, my: int) -> np.ndarray:
        rx0, ry0, s, ox, oy = self.view_transform
        h, w = self.img.shape[:2]
        ix = np.clip(rx0 + (mx - ox) / s, 0, w - 1)
        iy = np.clip(ry0 + (my - oy) / s, 0, h - 1)
        return np.array([ix, iy], dtype=np.float32)

    def start_ocr_edit(self) -> None:
        self.editing_ocr = True
        self.edit_buffer = self.curr_ocr_text

    def commit_ocr_edit(self) -> None:
        cleaned = self.edit_buffer.strip().upper()
        if cleaned != self.curr_ocr_text or not self.ocr_manual:
            if self.prev_ocr_text is None:
                self.prev_ocr_text = self.curr_ocr_text
                self.prev_ocr_conf = self.curr_ocr_conf
            self.curr_ocr_text = cleaned
            self.curr_ocr_conf = 1.0 if cleaned else 0.0
            self.ocr_modified = True
            self.ocr_manual = True
            self.ocr_dirty = False
        self.editing_ocr = False

    def rerun_ocr(self) -> None:
        if not self.quads or self.img is None:
            return
        self.editing_ocr = False
        self.ocr_busy = True
        cv2.imshow(self.win_name, self.render())
        cv2.waitKey(1)

        try:
            if self.ocr_model is None:
                from fast_plate_ocr import LicensePlateRecognizer
                self.ocr_model = LicensePlateRecognizer("cct-s-v2-global-model")

            crop_bgr = warp_preview(self.img, self.quads[self.active_quad])
            blur = cv2.GaussianBlur(crop_bgr, (0, 0), sigmaX=1.0)
            sharp_bgr = cv2.addWeighted(crop_bgr, 1.5, blur, -0.5, 0)
            ocr_rgb = cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2RGB)

            preds = self.ocr_model.run([ocr_rgb], return_confidence=True)
            new_text, new_conf = parse_ocr(preds[0])

            if self.prev_ocr_text is None:
                self.prev_ocr_text = self.curr_ocr_text
                self.prev_ocr_conf = self.curr_ocr_conf

            self.curr_ocr_text = new_text
            self.curr_ocr_conf = new_conf
            self.ocr_modified = True
            self.ocr_manual = False
            self.ocr_dirty = False
        finally:
            self.ocr_busy = False

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # 1. Clickable sidebar buttons
            if self.ocr_btn_rect is not None:
                bx0, by0, bx1, by1 = self.ocr_btn_rect
                if bx0 <= x <= bx1 and by0 <= y <= by1:
                    self.rerun_ocr()
                    return

            if self.edit_btn_rect is not None:
                bx0, by0, bx1, by1 = self.edit_btn_rect
                if bx0 <= x <= bx1 and by0 <= y <= by1:
                    if self.editing_ocr:
                        self.commit_ocr_edit()
                    else:
                        self.start_ocr_edit()
                    return

            # 2. Corner dot hit inside image viewport
            if self.editing_ocr or x >= self.view_w or not self.quads:
                return
            best_dist = max(18.0, 20.0 * self.ui_scale)
            best_hit = None
            for qi, q in enumerate(self.quads):
                for ci in range(4):
                    sx, sy = self.img_to_screen(q[ci])
                    dist = np.hypot(x - sx, y - sy)
                    if dist < best_dist:
                        best_dist = dist
                        best_hit = (qi, ci)
            if best_hit is not None:
                self.dragging = best_hit
                self.active_quad = best_hit[0]

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            qi, ci = self.dragging
            self.quads[qi][ci] = self.screen_to_img(x, y)
            self.corners_modified = True

        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging is not None:
                self.dragging = None
                self.ocr_dirty = True
                self.update_crop()

    def _draw_button(
        self,
        canvas: np.ndarray,
        rect: tuple[int, int, int, int],
        label: str,
        bg_col: tuple[int, int, int],
        border_col: tuple[int, int, int],
    ) -> None:
        bx0, by0, bx1, by1 = rect
        u = self.ui_scale
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), bg_col, -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), border_col, 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50 * u, 2)
        tx = bx0 + max((bx1 - bx0 - tw) // 2, 6)
        ty = by0 + (by1 - by0 + th) // 2
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50 * u, (255, 255, 255), 2, cv2.LINE_AA)

    def render(self) -> np.ndarray:
        self.sync_window_size()
        rec = self.queue[self.idx]

        rx0, ry0, rx1, ry1 = self.locked_crop
        roi = self.img[ry0:ry1, rx0:rx1]
        rh, rw = roi.shape[:2]

        s = min(self.view_w / max(rw, 1), self.win_h / max(rh, 1))
        nw, nh = int(round(rw * s)), int(round(rh * s))
        ox, oy = (self.view_w - nw) // 2, (self.win_h - nh) // 2
        self.view_transform = (rx0, ry0, s, ox, oy)

        canvas = np.full((self.win_h, self.win_w, 3), 24, dtype=np.uint8)
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_LINEAR)

        # Draw polygons & draggable corners
        dot_r = int(round(6 * self.ui_scale))
        line_t = max(2, int(round(2 * self.ui_scale)))
        for qi, q in enumerate(self.quads):
            pts = np.array([self.img_to_screen(p) for p in q], dtype=np.int32)
            col = (0, 255, 255) if qi == self.active_quad else (150, 150, 150)
            cv2.polylines(canvas, [pts], True, col, line_t, cv2.LINE_AA)
            for ci, (sx, sy) in enumerate(pts):
                cv2.circle(canvas, (sx, sy), dot_r, CORNER_COLORS[ci], -1)
                cv2.circle(canvas, (sx, sy), dot_r + 1, (255, 255, 255), 1)

        cv2.line(canvas, (self.view_w, 0), (self.view_w, self.win_h), (55, 55, 55), 1)

        # Right sidebar
        u = self.ui_scale
        pad = int(round(14 * u))
        sx0 = self.view_w + pad
        y = int(round(32 * u))

        cv2.putText(
            canvas, f"{self.idx + 1} / {len(self.queue)}", (sx0, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72 * u, (255, 255, 255), 2, cv2.LINE_AA,
        )
        y += int(round(28 * u))
        cv2.putText(
            canvas, f"[{rec['split'].upper()}] {rec['out_name']}", (sx0, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48 * u, (200, 220, 255), 1, cv2.LINE_AA,
        )
        y += int(round(24 * u))

        # OCR readout or inline edit box
        if self.editing_ocr:
            box_h = int(round(34 * u))
            bx0, by0, bx1, by1 = sx0, y - int(round(18 * u)), self.win_w - pad, y - int(round(18 * u)) + box_h
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (45, 55, 70), -1)
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0, 220, 255), 2)
            cv2.putText(
                canvas, f"{self.edit_buffer}_", (bx0 + 8, by0 + int(round(23 * u))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60 * u, (255, 255, 255), 2, cv2.LINE_AA,
            )
            y = by1 + int(round(18 * u))
            cv2.putText(
                canvas, "Type plate -> Enter=OK  Esc=Cancel", (sx0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42 * u, (0, 220, 255), 1, cv2.LINE_AA,
            )
            y += int(round(18 * u))
        else:
            needs_flag = (not self.ocr_manual) and (self.curr_ocr_conf < MIN_OCR_CONF or len(self.curr_ocr_text) < 4)
            flag_col = (0, 90, 255) if needs_flag else (80, 220, 80)
            tag = "MANUAL" if self.ocr_manual else f"c={self.curr_ocr_conf:.2f}"
            cv2.putText(
                canvas, f"OCR: {self.curr_ocr_text or 'NONE'}  ({tag})", (sx0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52 * u, flag_col, max(1, int(round(1.5 * u))), cv2.LINE_AA,
            )
            y += int(round(20 * u))

        if self.prev_ocr_text is not None:
            cv2.putText(
                canvas, f"Prev: {self.prev_ocr_text or 'NONE'} (c={self.prev_ocr_conf:.2f})", (sx0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44 * u, (165, 165, 165), 1, cv2.LINE_AA,
            )
            y += int(round(20 * u))

        if (self.corners_modified or self.ocr_modified) and not self.editing_ocr:
            cv2.putText(
                canvas, "MODIFIED (Enter/Space to save)", (sx0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44 * u, (0, 220, 255), 1, cv2.LINE_AA,
            )
            y += int(round(16 * u))

        # Live rectified plate preview
        if self.quads:
            crop = warp_preview(self.img, self.quads[self.active_quad])
            ch, cw = crop.shape[:2]
            pw = self.side_w - 2 * pad
            ph = min(int(round(ch * (pw / max(cw, 1)))), int(round(135 * u)))
            crop_res = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA)
            py0 = y + int(round(6 * u))
            if py0 + ph < self.win_h - 10:
                canvas[py0 : py0 + ph, sx0 : sx0 + pw] = crop_res
                cv2.rectangle(canvas, (sx0 - 1, py0 - 1), (sx0 + pw, py0 + ph), (120, 120, 120), 1)
            y = py0 + ph + int(round(14 * u))

        # Action buttons
        btn_h = int(round(34 * u))
        self.ocr_btn_rect = None
        if (self.ocr_dirty or self.ocr_busy) and self.dragging is None and not self.editing_ocr:
            rect = (sx0, y, self.win_w - pad, y + btn_h)
            bg = (80, 80, 80) if self.ocr_busy else (180, 115, 25)
            lbl = "Running OCR..." if self.ocr_busy else "Re-run OCR  [O]"
            self._draw_button(canvas, rect, lbl, bg, (240, 220, 170))
            if not self.ocr_busy:
                self.ocr_btn_rect = rect
            y += btn_h + int(round(8 * u))

        self.edit_btn_rect = None
        if self.dragging is None and not self.ocr_busy:
            rect = (sx0, y, self.win_w - pad, y + btn_h)
            if self.editing_ocr:
                self._draw_button(canvas, rect, "Confirm OCR  [Enter]", (45, 135, 65), (170, 240, 180))
            else:
                self._draw_button(canvas, rect, "Edit OCR  [E]", (70, 85, 105), (180, 195, 215))
            self.edit_btn_rect = rect
            y += btn_h + int(round(16 * u))

        # Legend & controls
        for cname, ccol in zip(CORNER_NAMES, CORNER_COLORS):
            if y > self.win_h - 10:
                break
            cv2.circle(canvas, (sx0 + int(round(8 * u)), y - int(round(5 * u))), int(round(5 * u)), ccol, -1)
            cv2.putText(
                canvas, cname, (sx0 + int(round(20 * u)), y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44 * u, (220, 220, 220), 1, cv2.LINE_AA,
            )
            y += int(round(20 * u))

        controls = [
            "",
            "Drag dot : Move corner",
            "E : Edit OCR manually",
            "O : Re-run OCR model",
            "Space/Enter : Save & Next",
            "B : Back (prev image)",
            "Z : Toggle Zoom / Full",
            "R : Reset corners & OCR",
            "D : Reject -> _rejected/",
            "Q / Esc : Quit",
        ]
        for line in controls:
            if y > self.win_h - 8:
                break
            cv2.putText(
                canvas, line, (sx0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43 * u, (185, 185, 185), 1, cv2.LINE_AA,
            )
            y += int(round(21 * u))

        return canvas

    def mark_done(self, rec: dict) -> None:
        with self.done_file.open("a", encoding="utf-8") as f:
            f.write(f"{rec['split']}/{rec['out_name']}\n")

    def run(self) -> None:
        if not self.queue:
            print("Nothing to review — queue is empty.")
            return

        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, self.win_w, self.win_h)
        cv2.setMouseCallback(self.win_name, self.on_mouse)
        self.load_current()

        saved_edits = 0
        rejected = 0

        while 0 <= self.idx < len(self.queue):
            if cv2.getWindowProperty(self.win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            cv2.imshow(self.win_name, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            rec = self.queue[self.idx]

            # Inline OCR text-editing mode captures all keystrokes
            if self.editing_ocr:
                if key == 13:  # Enter -> confirm
                    self.commit_ocr_edit()
                elif key == 27:  # Esc -> cancel
                    self.editing_ocr = False
                elif key in (8, 127):  # Backspace
                    self.edit_buffer = self.edit_buffer[:-1]
                elif 32 <= key <= 126:
                    ch = chr(key).upper()
                    if (ch.isalnum() or ch == "-") and len(self.edit_buffer) < 12:
                        self.edit_buffer += ch
                continue

            # Normal QA navigation mode
            if key in (ord("q"), 27):
                break
            elif key == ord("e"):
                self.start_ocr_edit()
            elif key == ord("z"):
                self.zoomed = not self.zoomed
                self.update_crop()
            elif key == ord("r"):
                self.quads = [q.copy() for q in self.orig_quads]
                self.corners_modified = False
                self.ocr_modified = False
                self.ocr_manual = False
                self.ocr_dirty = False
                self.curr_ocr_text = rec["plate_text"]
                self.curr_ocr_conf = rec["min_conf"]
                self.prev_ocr_text = None
                self.prev_ocr_conf = None
                self.update_crop()
            elif key == ord("o"):
                self.rerun_ocr()
            elif key == ord("b"):
                if self.idx > 0:
                    self.idx -= 1
                    self.load_current()
            elif key in (13, 32):
                if self.corners_modified or self.ocr_modified:
                    h, w = self.img.shape[:2]
                    if self.corners_modified:
                        write_labels(rec["lbl_path"], self.quads, w, h)
                    update_plate_bank(
                        self.dataset_dir,
                        rec,
                        self.img,
                        self.quads,
                        self.active_quad,
                        self.curr_ocr_text,
                        corners_changed=self.corners_modified,
                    )
                    if self.ocr_modified:
                        update_metadata_csv(
                            self.dataset_dir,
                            rec,
                            self.active_quad,
                            self.curr_ocr_text,
                            self.curr_ocr_conf,
                            manually_verified=self.ocr_manual,
                        )
                    rec["plate_text"] = self.curr_ocr_text
                    rec["min_conf"] = self.curr_ocr_conf
                    saved_edits += 1
                self.mark_done(rec)
                self.idx += 1
                self.load_current()
            elif key == ord("d"):
                quarantine_item(self.dataset_dir, rec)
                self.mark_done(rec)
                rejected += 1
                self.queue.pop(self.idx)
                if self.idx >= len(self.queue):
                    break
                self.load_current()

        cv2.destroyAllWindows()
        print(f"QA session finished | Edited: {saved_edits} | Quarantined: {rejected}")


def main():
    parser = argparse.ArgumentParser(description="Interactive 4-corner QA review for dataset_v1.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset_v1"))
    parser.add_argument("--split", choices=["all", "val", "train"], default="all")
    parser.add_argument("--flagged-only", action="store_true", help="Only review rows marked needs_review=YES")
    parser.add_argument("--resume", action="store_true", help="Skip images already approved in qa_done.txt")
    args = parser.parse_args()

    done_file = args.dataset_dir / "qa_done.txt"
    done_set = set()
    if args.resume and done_file.exists():
        done_set = {line.strip() for line in done_file.read_text(encoding="utf-8").splitlines() if line.strip()}

    queue = load_queue(args.dataset_dir, args.split, args.flagged_only, done_set)
    print(f"Loaded {len(queue)} images for interactive QA.")
    InteractiveQA(args.dataset_dir, queue, done_file).run()


if __name__ == "__main__":
    main()