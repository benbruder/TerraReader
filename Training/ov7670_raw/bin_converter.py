"""
Continuous watcher for OV7670 640x480 RGB565 JTAG dumps.
- Watches WATCH_DIR for incoming *.bin files (exact 614,400-byte frames)
- Converts each completed .bin to a lossless .png in WATCH_DIR/out/
- Moves the processed .bin into WATCH_DIR/bins/
"""

from __future__ import annotations
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_WATCH_DIR = Path(
    r"C:/Users/Ben/Documents/Quartus Projects/IPFInalProject/Training/ov7670_raw"
)
WIDTH = 640
HEIGHT = 480
FRAME_BYTES = WIDTH * HEIGHT * 2  # 614,400 bytes (16-bit RGB565)


def rgb565_bytes_to_bgr(data: bytes, replicate_lsb: bool = False) -> np.ndarray:
    """Unpacks little-endian 16-bit RGB565 bytes into a 640x480 uint8 BGR image."""
    raw = np.frombuffer(data, dtype="<u2").reshape((HEIGHT, WIDTH))

    r5 = ((raw >> 11) & 0x1F).astype(np.uint8)
    g6 = ((raw >> 5) & 0x3F).astype(np.uint8)
    b5 = (raw & 0x1F).astype(np.uint8)

    if replicate_lsb:
        r = (r5 << 3) | (r5 >> 2)
        g = (g6 << 2) | (g6 >> 4)
        b = (b5 << 3) | (b5 >> 2)
    else:
        r = r5 << 3
        g = g6 << 2
        b = b5 << 3

    return np.stack([b, g, r], axis=-1)


def process_bin(
    bin_path: Path,
    out_dir: Path,
    bins_dir: Path,
    replicate_lsb: bool = False,
) -> bool:
    """
    Converts a single .bin file once System Console has finished writing it.
    Returns True if converted and moved, False if still being written.
    """
    try:
        if bin_path.stat().st_size != FRAME_BYTES:
            return False
        data = bin_path.read_bytes()
    except (PermissionError, OSError):
        # System Console still holds a write lock; retry on next poll
        return False

    if len(data) != FRAME_BYTES:
        return False

    bgr = rgb565_bytes_to_bgr(data, replicate_lsb=replicate_lsb)
    out_path = out_dir / f"{bin_path.stem}.png"

    if not cv2.imwrite(str(out_path), bgr):
        print(f"ERROR: Failed to write {out_path}")
        return False

    try:
        shutil.move(str(bin_path), str(bins_dir / bin_path.name))
    except (PermissionError, OSError):
        # Rare race if handle closed a millisecond later; next poll will clean up
        return False

    print(f"Converted -> out/{out_path.name}  (moved {bin_path.name} -> bins/)")
    return True


def watch_loop(watch_dir: Path, poll_sec: float, replicate_lsb: bool) -> None:
    out_dir = watch_dir / "out"
    bins_dir = watch_dir / "bins"
    watch_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins_dir.mkdir(parents=True, exist_ok=True)

    print(f"Watching: {watch_dir}")
    print(f"  PNGs -> {out_dir}")
    print(f"  BINs -> {bins_dir}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            # Only inspect top-level .bin files (ignores batch_counter.txt, out/, bins/, and temp _*.bin)
            candidates = sorted(
                p for p in watch_dir.glob("*.bin")
                if p.is_file() and not p.name.startswith("_")
            )
            for bin_path in candidates:
                process_bin(bin_path, out_dir, bins_dir, replicate_lsb=replicate_lsb)

            time.sleep(poll_sec)
    except KeyboardInterrupt:
        print("\nStopped watcher.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuously convert incoming OV7670 .bin frames to .png.")
    parser.add_argument("--watch-dir", type=Path, default=DEFAULT_WATCH_DIR)
    parser.add_argument("--poll", type=float, default=0.4, help="Polling interval in seconds")
    parser.add_argument(
        "--replicate-lsb",
        action="store_true",
        help="Replicate top MSBs into lower bits (match OV7670Config.rgb565_mode='replicate')",
    )
    args = parser.parse_args()
    watch_loop(args.watch_dir, poll_sec=args.poll, replicate_lsb=args.replicate_lsb)


if __name__ == "__main__":
    main()