#!/usr/bin/env python3
import argparse
from pathlib import Path
import shutil
import csv
import sys

import cv2
import numpy as np


def is_red_overlay(img_bgr: np.ndarray,
                   sat_min: int = 80,
                   val_min: int = 80,
                   red_frac_min: float = 0.001,
                   red_abs_min: int = 50) -> (bool, int, int, float):
    """
    Heuristic red-overlay detector.
    Works in HSV with two red hue bands: [0,10] and [170,180].

    Returns: (has_red, red_px, total_px, red_frac)
    """
    if img_bgr is None or img_bgr.size == 0:
        return False, 0, 0, 0.0

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Red bands in OpenCV HSV: H in [0,180]
    lower_red1 = (0, sat_min, val_min)
    upper_red1 = (10, 255, 255)
    lower_red2 = (170, sat_min, val_min)
    upper_red2 = (180, 255, 255)

    mask1 = cv2.inRange(hsv, np.array(lower_red1), np.array(upper_red1))
    mask2 = cv2.inRange(hsv, np.array(lower_red2), np.array(upper_red2))
    mask = cv2.bitwise_or(mask1, mask2)

    red_px = int(np.count_nonzero(mask))
    total_px = int(mask.size)
    red_frac = (red_px / total_px) if total_px > 0 else 0.0

    threshold = max(red_abs_min, int(red_frac_min * total_px))
    has_red = red_px >= threshold
    return has_red, red_px, total_px, red_frac


def main():
    parser = argparse.ArgumentParser(
        description="Separate bladder/no_bladder images based on red overlay from processed PDF slices."
    )
    parser.add_argument("processed_dir", type=Path,
                        help="Path to the processed/ folder (contains per-patient subfolders).")
    parser.add_argument("--out-root", type=Path, default=None,
                        help="Output root folder (default: sibling 'processed_classes' next to processed_dir).")
    parser.add_argument("--exts", nargs="+", default=[".png", ".jpg", ".jpeg"],
                        help="Image extensions to consider (default: .png .jpg .jpeg).")
    parser.add_argument("--sat-min", type=int, default=80,
                        help="Minimum saturation for red pixels in HSV (default: 80).")
    parser.add_argument("--val-min", type=int, default=80,
                        help="Minimum value/brightness for red pixels in HSV (default: 80).")
    parser.add_argument("--red-frac-min", type=float, default=0.001,
                        help="Minimum fraction of red pixels to consider overlay present (default: 0.001 = 0.1%).")
    parser.add_argument("--red-abs-min", type=int, default=50,
                        help="Minimum absolute red pixels to consider overlay present (default: 50).")
    parser.add_argument("--copy", action="store_true",
                        help="Copy files (default).")
    parser.add_argument("--move", action="store_true",
                        help="Move files instead of copying.")
    parser.add_argument("--manifest", type=str, default="manifest_classes.csv",
                        help="Filename for output CSV manifest (default: manifest_classes.csv).")
    args = parser.parse_args()

    processed_dir = args.processed_dir.expanduser().resolve()
    if not processed_dir.is_dir():
        print(f"ERROR: {processed_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    # Determine output root: sibling 'processed_classes' by default
    out_root = args.out_root
    if out_root is None:
        out_root = processed_dir.parent / "processed_classes"
    out_root.mkdir(parents=True, exist_ok=True)

    out_bladder = out_root / "bladder"
    out_no_bladder = out_root / "no_bladder"
    out_bladder.mkdir(parents=True, exist_ok=True)
    out_no_bladder.mkdir(parents=True, exist_ok=True)

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.exts}
    action = "move" if args.move else "copy"

    manifest_path = out_root / args.manifest
    with open(manifest_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "patient_folder", "image_name", "src_path", "dst_path",
            "label", "red_pixels", "total_pixels", "red_fraction"
        ])

        # Iterate patient subfolders
        patient_dirs = sorted([p for p in processed_dir.iterdir() if p.is_dir()])
        print(f"Found {len(patient_dirs)} patient folder(s) in {processed_dir}")

        for pdir in patient_dirs:
            images = sorted([im for im in pdir.iterdir() if im.is_file() and im.suffix.lower() in exts])
            if not images:
                continue

            print(f"\nProcessing: {pdir.name}  ({len(images)} image(s))")
            for img_path in images:
                img = cv2.imread(img_path.as_posix(), cv2.IMREAD_COLOR)
                has_red, red_px, tot_px, red_frac = is_red_overlay(
                    img,
                    sat_min=args.sat_min,
                    val_min=args.val_min,
                    red_frac_min=args.red_frac_min,
                    red_abs_min=args.red_abs_min,
                )

                label = "bladder" if has_red else "no_bladder"
                dst_dir = out_bladder if has_red else out_no_bladder

                # Keep original patient folder context in filename to avoid collisions
                # e.g., ZGT_1_Bifasisch...__page_003.png
                safe_patient = pdir.name.replace("/", "_")
                dst_name = f"{safe_patient}__{img_path.name}"
                dst_path = dst_dir / dst_name

                if args.move:
                    shutil.move(img_path.as_posix(), dst_path.as_posix())
                else:
                    shutil.copy2(img_path.as_posix(), dst_path.as_posix())

                writer.writerow([
                    pdir.name, img_path.name, img_path.as_posix(), dst_path.as_posix(),
                    label, red_px, tot_px, f"{red_frac:.6f}"
                ])

    print(f"\nDone. Classes written to:\n  - {out_bladder}\n  - {out_no_bladder}\nManifest: {manifest_path}")
    print(f"Operation: {action}d files.")
    

if __name__ == "__main__":
    main()
