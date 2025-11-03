#!/usr/bin/env python3
import os
import argparse
import time
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from Data import dataloaders
from Models import models
from Metrics import performance_metrics

# --------------------- utils ---------------------
def load_checkpoint_into(model, ckpt_path):
    """Load ckpt that may be raw state_dict or dict with 'model_state_dict', and may include 'module.' prefixes."""
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    new_state = {}
    for k, v in state.items():
        new_state[k.replace("module.", "", 1)] = v
    model.load_state_dict(new_state, strict=False)
    return model

def build_model(device, train_dataset):
    model = models.FCBFormer().to(device)
    ckpt_path = os.path.join("Trained models", f"FCBFormer_{train_dataset}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    load_checkpoint_into(model, ckpt_path)
    model.eval()
    return model

def infer_transform(size):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((size, size), antialias=True),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

def save_mask(path, mask_01):
    """mask_01: HxW in {0,1} or [0,1]; writes 0/255 PNG."""
    mask = (mask_01.astype(np.float32) > 0.5).astype(np.uint8) * 255
    cv2.imwrite(path, mask)

# --------------------- dataset mode ---------------------
def build_dataset_mode(args, device):
    if args.test_dataset == "Kvasir":
        img_path   = os.path.join(args.root, "images", "*")
        input_paths = sorted(glob.glob(img_path))
        mask_path  = os.path.join(args.root, "masks", "*")
        target_paths = sorted(glob.glob(mask_path))
    elif args.test_dataset == "CVC":
        img_path   = os.path.join(args.root, "Original", "*")
        input_paths = sorted(glob.glob(img_path))
        mask_path  = os.path.join(args.root, "Ground Truth", "*")
        target_paths = sorted(glob.glob(mask_path))
    elif args.test_dataset == "MST":
        # images/<name>.<ext>  <->  masks/<name>_mask.png
        img_dir  = os.path.join(args.root, "images")
        mask_dir = os.path.join(args.root, "masks")
        imgs = sorted(glob.glob(os.path.join(img_dir, "*")))
        input_paths, target_paths = [], []
        for ip in imgs:
            stem = os.path.splitext(os.path.basename(ip))[0]
            mp = os.path.join(mask_dir, f"{stem}_mask.png")
            if os.path.exists(mp):
                input_paths.append(ip)
                target_paths.append(mp)
        if not input_paths:
            raise RuntimeError(f"No paired images/masks found under {args.root}")
    else:
        raise ValueError(f"Unknown dataset {args.test_dataset}")

    _, test_loader, _ = dataloaders.get_dataloaders(input_paths, target_paths, batch_size=1)

    # same split indices used for naming
    _, test_indices, _ = dataloaders.split_ids(len(target_paths))
    target_paths = [target_paths[i] for i in test_indices]

    perf = performance_metrics.DiceScore()
    model = build_model(device, args.train_dataset)

    return test_loader, target_paths, perf, model

@torch.no_grad()
def predict_dataset(args, device):
    test_loader, target_paths, perf_measure, model = build_dataset_mode(args, device)

    out_dir = args.out_dir or os.path.join(
        "Predictions", f"Trained on {args.train_dataset}", f"Tested on {args.test_dataset}"
    )
    os.makedirs(out_dir, exist_ok=True)

    t = time.time()
    perf_acc = []

    for i, (data, target) in enumerate(test_loader):
        data, target = data.to(device), target.to(device)

        logits = model(data)                       # (B,1,H,W) logits
        prob   = torch.sigmoid(logits)
        pred01 = (prob > args.threshold).float()   # (B,1,H,W)

        perf_acc.append(perf_measure(logits, target).item())

        # save as 0/255 PNG using GT basename
        basename = os.path.basename(target_paths[i])
        save_path = os.path.join(out_dir, basename)
        mask_np = np.squeeze(pred01.cpu().numpy()).astype(np.uint8)  # HxW
        save_mask(save_path, mask_np)

        pct = 100.0 * (i + 1) / len(test_loader)
        msg = f"\rTest: [{i+1}/{len(test_loader)} ({pct:.1f}%)]\tAvg Dice: {np.mean(perf_acc):.6f}\tTime: {time.time()-t:.6f}"
        print(msg, end="" if i + 1 < len(test_loader) else "\n")

# --------------------- single-image mode ---------------------
@torch.no_grad()
def predict_single_image(args, device):
    model = build_model(device, args.train_dataset)
    tfm = infer_transform(args.size)

    # load image (RGB), keep original size for optional upsample
    pil = Image.open(args.image).convert("RGB")
    orig_w, orig_h = pil.size
    x = tfm(pil).unsqueeze(0).to(device)         # (1,3,S,S)

    logits = model(x)                             # (1,1,S,S)
    prob   = torch.sigmoid(logits)[0, 0].cpu().numpy()  # SxS in [0,1]
    pred01 = (prob > args.threshold).astype(np.uint8)   # SxS in {0,1}

    # optional: resize back to original image size
    if args.keep_size:
        pred01 = cv2.resize(pred01, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # output path
    out_dir = args.out_dir or "Predictions_single"
    os.makedirs(out_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_name = f"{stem}_mask.png"
    save_path = os.path.join(out_dir, out_name)
    save_mask(save_path, pred01)

    print(f"[OK] Saved mask ? {save_path}")

# --------------------- CLI ---------------------
def get_args():
    p = argparse.ArgumentParser(description="Make predictions on dataset or a single image.")
    p.add_argument("--train-dataset", type=str, required=True, choices=["Kvasir", "CVC", "MST"],
                   help="Which checkpoint to load (FCBFormer_<train-dataset>.pt).")
    p.add_argument("--test-dataset",  type=str, choices=["Kvasir", "CVC", "MST"],
                   help="Dataset to iterate over (ignored if --image is given).")
    p.add_argument("--data-root",     type=str, dest="root",
                   help="Root with images/ and masks/. Required if not using --image.")
    p.add_argument("--out-dir",       type=str, default="",
                   help="Output folder. Defaults to Predictions/... for dataset mode, or Predictions_single for single-image mode.")
    p.add_argument("--size",          type=int, default=352, help="Inference resize (H=W).")
    p.add_argument("--threshold",     type=float, default=0.5, help="Mask threshold after sigmoid.")
    p.add_argument("--keep-size",     action="store_true", help="For --image: resize mask back to original size.")
    p.add_argument("--image",         type=str, default="", help="Path to a single image to segment. If set, dataset args are ignored.")
    return p.parse_args()

def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.image:  # single-image mode
        predict_single_image(args, device)
    else:           # dataset mode
        if not args.test_dataset or not args.root:
            raise SystemExit("When not using --image, you must provide --test-dataset and --data-root.")
        predict_dataset(args, device)

if __name__ == "__main__":
    main()
