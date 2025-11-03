#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import csv

import cv2
import numpy as np


def red_overlay_mask(
    img_bgr: np.ndarray,
    sat_min: int = 80,
    val_min: int = 80,
    red_frac_min: float = 0.0005,
    red_abs_min: int = 30,
    morph_close: int = 3,
) -> np.ndarray:
    """
    Detect 'red / near-red' overlay in BGR image using HSV thresholding.
    Returns a uint8 mask (0 or 255).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Two red hue bands in OpenCV HSV space (H: 0..180)
    lower1 = np.array([0,   sat_min, val_min], dtype=np.uint8)
    upper1 = np.array([10,  255,     255],     dtype=np.uint8)
    lower2 = np.array([170, sat_min, val_min], dtype=np.uint8)
    upper2 = np.array([180, 255,     255],     dtype=np.uint8)

    m1 = cv2.inRange(hsv, lower1, upper1)
    m2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(m1, m2)

    red_px = int(np.count_nonzero(mask))
    total_px = mask.size
    thr = max(red_abs_min, int(red_frac_min * total_px))

    if red_px < thr:
        return np.zeros_like(mask)

    # Optional small morphological close to fill thin gaps in the overlay
    if morph_close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close, morph_close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    # Ensure 0/255
    mask = (mask > 0).astype(np.uint8) * 255
    return mask


def main():
    ap = argparse.ArgumentParser(
        description="Create binary masks from red overlays and clean images by removing the overlays."
    )
    ap.add_argument("bladder_dir", type=Path,
                    help="Path to processed_classes/bladder directory (input images).")

    # Primary pass thresholds
    ap.add_argument("--sat-min", type=int, default=80, help="HSV S minimum for red (default 80).")
    ap.add_argument("--val-min", type=int, default=80, help="HSV V minimum for red (default 80).")
    ap.add_argument("--red-frac-min", type=float, default=0.0005, help="Min red fraction (default 0.0005 = 0.05%).")
    ap.add_argument("--red-abs-min", type=int, default=30, help="Min absolute red pixels (default 30).")
    ap.add_argument("--morph-close", type=int, default=3, help="Kernel size for closing (0 to disable).")
    ap.add_argument("--inpaint-radius", type=int, default=3, help="Inpaint radius (pixels) for annotation removal.")
    ap.add_argument("--method", choices=["telea", "ns"], default="telea",
                    help="Inpainting method: telea or ns (default telea).")

    # Second pass (optional)
    ap.add_argument("--second-pass", action="store_true",
                    help="Run a second detect+inpaint pass to remove faint residual red.")
    ap.add_argument("--second-pass-radius", type=int, default=2,
                    help="Inpaint radius for the second pass (default 2).")
    ap.add_argument("--second-pass-dilate", type=int, default=1,
                    help="Extra dilation iterations before second inpaint (default 1).")

    # Grayscale output mode
    ap.add_argument("--gray-mode", choices=["1ch", "3ch"], default="3ch",
                    help="Save cleaned images as grayscale: '1ch' (single channel) or '3ch' (gray replicated). Default: 3ch.")
    ap.add_argument("--median-ksize", type=int, default=3,
                help="Median filter kernel size (odd =3). Use 0 to disable. Default: 3.")
    ap.add_argument("--mask-mode", choices=["1ch", "3ch"], default="1ch",
                help="Save binary masks as '1ch' (single channel) or '3ch' (replicated RGB). Default: 1ch.")

    ap.add_argument("--exts", nargs="+", default=[".png", ".jpg", ".jpeg"], help="Image extensions to read.")
    ap.add_argument("--manifest", default="manifest_masks.csv", help="Output CSV manifest filename.")
    args = ap.parse_args()
    
    if args.median_ksize not in (0, 1) and (args.median_ksize < 3 or args.median_ksize % 2 == 0):
        print("ERROR: --median-ksize must be 0 (disable) or an odd integer =3.", file=sys.stderr)
        sys.exit(1)

    bladder_dir = args.bladder_dir.expanduser().resolve()
    if not bladder_dir.is_dir():
        print(f"ERROR: {bladder_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    # Output root is sibling of the original 'processed' directory:
    # processed_classes -> parent -> processed_zgt
    out_root = bladder_dir.parent.parent / "processed_zgt"
    out_images = out_root / "images"
    out_masks = out_root / "masks"
    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.exts}
    inpaint_flag = cv2.INPAINT_TELEA if args.method == "telea" else cv2.INPAINT_NS

    images = sorted([p for p in bladder_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not images:
        print(f"No images found in {bladder_dir} with extensions {sorted(exts)}.", file=sys.stderr)
        sys.exit(0)

    manifest_path = out_root / args.manifest
    with open(manifest_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["src_path", "dst_image", "dst_mask", "red_pixels", "total_pixels", "red_fraction"])

        for src in images:
            img = cv2.imread(src.as_posix(), cv2.IMREAD_COLOR)
            if img is None:
                print(f"WARNING: could not read {src.name}, skipping.", file=sys.stderr)
                continue

            # 1) Save original annotated image first (will be overwritten after cleaning)
            dst_img = out_images / src.name
            cv2.imwrite(dst_img.as_posix(), img)

            # 2) Make binary mask (255 = bladder) - primary pass
            mask = red_overlay_mask(
                img,
                sat_min=args.sat_min,
                val_min=args.val_min,
                red_frac_min=args.red_frac_min,
                red_abs_min=args.red_abs_min,
                morph_close=args.morph_close,
            )
            dst_msk = out_masks / (src.stem + "_mask.png")
            if args.mask_mode == "3ch":
                # replicate single-channel mask to 3 channels (BGR) for pipelines expecting RGB inputs
                mask_to_save = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            else:
                mask_to_save = mask
            cv2.imwrite(dst_msk.as_posix(), mask_to_save)


            # 3) Inpaint to remove annotations (primary pass)
            img_for_clean = cv2.imread(dst_img.as_posix(), cv2.IMREAD_COLOR)
            if np.count_nonzero(mask) > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                mask_inp = cv2.dilate(mask, k, iterations=1)  # small dilation to catch anti-aliased edge
                clean = cv2.inpaint(img_for_clean, mask_inp, args.inpaint_radius, inpaint_flag)
            else:
                clean = img_for_clean

            # 4) Optional second pass for faint remnants
            if args.second_pass:
                residual = red_overlay_mask(
                    clean,
                    sat_min=max(50, args.sat_min - 20),
                    val_min=max(50, args.val_min - 20),
                    red_frac_min=0.0,
                    red_abs_min=10,
                    morph_close=max(0, args.morph_close - 1),
                )
                if np.count_nonzero(residual) > 0:
                    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    if args.second_pass_dilate > 0:
                        residual = cv2.dilate(residual, k2, iterations=args.second_pass_dilate)
                    clean = cv2.inpaint(clean, residual, args.second_pass_radius, inpaint_flag)

            # 5) Convert final cleaned image to grayscale before saving (as requested)
            gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
            if args.median_ksize and args.median_ksize >= 3 and args.median_ksize % 2 == 1:
                gray = cv2.medianBlur(gray, args.median_ksize)

            if args.gray_mode == "3ch":
                clean_out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                clean_out = gray

            cv2.imwrite(dst_img.as_posix(), clean_out)

            red_px = int(np.count_nonzero(mask))
            tot_px = int(mask.size)
            red_frac = (red_px / tot_px) if tot_px else 0.0
            writer.writerow([src.as_posix(), dst_img.as_posix(), dst_msk.as_posix(), red_px, tot_px, f"{red_frac:.6f}"])


    print(f"\nDone ?")
    print(f"Images (cleaned, grayscale {args.gray_mode}): {out_images}")
    print(f"Masks:                                     {out_masks} (mode: {args.mask_mode})")
    print(f"Manifest:                                  {manifest_path}")
    print("Note: original annotated images were written then overwritten with cleaned grayscale versions.")


if __name__ == "__main__":
    main()
