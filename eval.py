#!/usr/bin/env python3
import os, glob, argparse, csv, numpy as np
from sklearn.metrics import jaccard_score, f1_score, precision_score, recall_score
from skimage.io import imread
from skimage.transform import resize
from Data.dataloaders import split_ids

def to_bool_mask(arr, thr=0.5):
    """Accept HxW, HxWx1, HxWx3; values in [0..255] or [0..1]; return flat bool mask."""
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    a = arr.astype(np.float32)
    if a.max() > 1.0:
        a = a / 255.0
    return (a.flatten() > thr)

def read_gt_mask(path, out_hw=(352,352)):
    """Read GT and resize with NEAREST (no aliasing). Return flat bool."""
    m = imread(path)
    if m.ndim == 3:
        m = m.mean(axis=2)
    m = resize(m, out_hw, order=0, anti_aliasing=False, preserve_range=True)
    if m.max() > 1.0:
        m = m / 255.0
    return (m.flatten() > 0.5)

def stem(p):
    """Filename stem without '_mask' suffix."""
    s = os.path.splitext(os.path.basename(p))[0]
    return s[:-5] if s.endswith("_mask") else s

def collect_gt_paths(root, dataset):
    if dataset == "Kvasir":
        patt = os.path.join(root, "masks", "*")
    elif dataset == "CVC":
        patt = os.path.join(root, "Ground Truth", "*")
    elif dataset == "MST":
        patt = os.path.join(root, "masks", "*")  # <root>/masks/<name>_mask.png
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    paths = sorted(glob.glob(patt))
    if not paths:
        raise RuntimeError(f"No GT masks found under: {patt}")
    return paths

def collect_pred_paths(pred_dir, train_dataset, test_dataset):
    if pred_dir:
        patt = os.path.join(pred_dir, "*")
    else:
        patt = os.path.join("Predictions", f"Trained on {train_dataset}", f"Tested on {test_dataset}", "*")
    paths = sorted(glob.glob(patt))
    if not paths:
        raise RuntimeError(f"No predictions found under: {patt}")
    return paths

def match_by_stem(pred_paths, gt_paths):
    P = {stem(p): p for p in pred_paths}
    G = {stem(g): g for g in gt_paths}
    common = sorted(set(P) & set(G))
    return [(P[k], G[k]) for k in common], set(P) - set(common), set(G) - set(common)

def evaluate(args):
    gt_all = collect_gt_paths(args.root, args.test_dataset)
    preds_all = collect_pred_paths(args.pred_dir, args.train_dataset, args.test_dataset)

    # replicate train split for Kvasir/CVC if requested
    if args.use_split == "true" and args.test_dataset in ("Kvasir", "CVC"):
        _, test_idx, _ = split_ids(len(gt_all))
        gt_all = sorted([gt_all[i] for i in test_idx])

    pairs, miss_pred, miss_gt = match_by_stem(preds_all, gt_all)
    if not pairs:
        raise RuntimeError("No filename stem matches between predictions and GT.")
    if miss_pred:
        print(f"[WARN] {len(miss_pred)} predictions have no GT match (ignored).")
    if miss_gt:
        print(f"[WARN] {len(miss_gt)} GT masks have no prediction match (ignored).")

    dice_list, iou_list, prec_list, rec_list = [], [], [], []
    rows = []

    for i, (p_path, g_path) in enumerate(pairs, 1):
        pred_bool = to_bool_mask(imread(p_path), thr=args.threshold)
        gt_bool   = read_gt_mask(g_path, out_hw=(args.size, args.size))

        # length safety
        n = min(pred_bool.size, gt_bool.size)
        pred_bool, gt_bool = pred_bool[:n], gt_bool[:n]

        dice = f1_score(gt_bool, pred_bool)
        iou  = jaccard_score(gt_bool, pred_bool)
        prec = precision_score(gt_bool, pred_bool, zero_division=0)
        rec  = recall_score(gt_bool, pred_bool, zero_division=0)

        dice_list.append(dice); iou_list.append(iou)
        prec_list.append(prec); rec_list.append(rec)

        if i < len(pairs):
            print(
                f"\rTest: [{i}/{len(pairs)} ({100.0*i/len(pairs):.1f}%)] "
                f"Dice={np.mean(dice_list):.6f} IoU={np.mean(iou_list):.6f} "
                f"P={np.mean(prec_list):.6f} R={np.mean(rec_list):.6f}",
                end=""
            )
        else:
            print(
                f"\rTest: [{i}/{len(pairs)} (100.0%)] "
                f"Dice={np.mean(dice_list):.6f} IoU={np.mean(iou_list):.6f} "
                f"P={np.mean(prec_list):.6f} R={np.mean(rec_list):.6f}"
            )

        if args.csv:
            rows.append([os.path.basename(p_path), os.path.basename(g_path), dice, iou, prec, rec])

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prediction", "gt", "dice", "iou", "precision", "recall"])
            w.writerows(rows)
        print(f"[INFO] Wrote per-image metrics -> {args.csv}")

def get_args():
    p = argparse.ArgumentParser(description="Evaluate binary segmentation predictions.")
    p.add_argument("--train-dataset", type=str, required=True, choices=["Kvasir", "CVC", "MST"])
    p.add_argument("--test-dataset",  type=str, required=True, choices=["Kvasir", "CVC", "MST"])
    p.add_argument("--data-root",     type=str, required=True, dest="root",
                   help="Root containing masks/ (and images/ for MST).")
    p.add_argument("--pred-dir",      type=str, default="",
                   help="Directory with prediction images; if omitted, uses ./Predictions/Trained on X/Tested on Y/")
    p.add_argument("--size",          type=int, default=352, help="Eval size (H=W)")
    p.add_argument("--threshold",     type=float, default=0.5, help="Threshold on prediction PNG after normalizing to [0,1].")
    p.add_argument("--use-split",     type=str, default="false", choices=["true","false"],
                   help="Use train-time test split (for Kvasir/CVC). For MST usually false.")
    p.add_argument("--csv",           type=str, default="",
                   help="Optional CSV to save per-image metrics (e.g., results/eval.csv)")
    return p.parse_args()

def main():
    args = get_args()
    evaluate(args)

if __name__ == "__main__":
    main()
