#!/usr/bin/env python3
import argparse, os, re, cv2, torch, numpy as np
import torch.nn.functional as F
from torch import nn
from torchvision import transforms
from PIL import Image

from Models import models  # FCBFormer

# -------- utils --------
def sanitise(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)

def colourise_heatmap(gray_01, colormap=cv2.COLORMAP_TURBO):
    hm_uint8 = np.uint8(np.clip(gray_01 * 255.0, 0, 255))
    return cv2.applyColorMap(hm_uint8, colormap)

def overlay(image_bgr, heatmap_bgr, alpha=0.45):
    return cv2.addWeighted(heatmap_bgr, alpha, image_bgr, 1.0 - alpha, 0)

def load_checkpoint(model, ckpt_path, mgpu=False):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    if not mgpu:
        state = { (k.replace("module.", "", 1) if k.startswith("module.") else k): v
                  for k, v in state.items() }
    model.load_state_dict(state, strict=False)
    return model

def list_conv_layers(model, include_1x1=False):
    layers = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if not include_1x1 and tuple(m.kernel_size) == (1, 1):
                continue
            layers.append((n, m))
    return layers

def clean_layer_token(s: str) -> str:
    """
    Accept tokens copied from filenames, e.g.:
      '034_TB.LE.2.0.out_layers.2_cam.png'  ->  'TB.LE.2.0.out_layers.2'
      'TB.SFA.2.1.out_layers.2_overlay.jpg' ->  'TB.SFA.2.1.out_layers.2'
      'PH.1.in_layers.2'                    ->  'PH.1.in_layers.2'
    """
    base = os.path.basename(s)

    # remove leading numeric indices like '034_' or '034_045_'
    base = re.sub(r'^(?:\d+_)+', '', base)

    # strip a trailing '_cam' or '_overlay' plus optional file extension
    # but DO NOT treat '.2' as an extension
    base = re.sub(r'_(?:cam|overlay)(?:\.[A-Za-z0-9]+)?$', '', base)

    # also strip a pure image extension at the very end (if present)
    base = re.sub(r'\.(?:png|jpg|jpeg|bmp|tif|tiff)$', '', base, flags=re.IGNORECASE)

    return base


# -------- Grad-CAM core --------
class _ActGradCatcher:
    def __init__(self, layer):
        self.activations, self.gradients = None, None
        self.hf = layer.register_forward_hook(self._fwd)
        self.hb = layer.register_full_backward_hook(self._bwd)
    def _fwd(self, module, inp, out):
        self.activations = out.detach()
    def _bwd(self, module, gin, gout):
        self.gradients = gout[0].detach()
    def close(self):
        self.hf.remove(); self.hb.remove()

def gradcam_from_last_pass(acts, grads, gamma=0.5):
    cam = (grads.mean(dim=(2,3), keepdim=True) * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    outs = []
    for b in range(cam.size(0)):
        g = cam[b,0]
        g = g - g.min()
        g = g / (g.max() + 1e-6)
        g = g.pow(gamma)
        outs.append(g.unsqueeze(0))
    return torch.stack(outs, dim=0)  # (B,1,h,w)

# -------- main --------
def main():
    ap = argparse.ArgumentParser("Grad-CAM overlays for specific layers (single image).")
    ap.add_argument("--image", required=True, help="Path to one RGB/grayscale image.")
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint .pt")
    ap.add_argument("--out", default="gradcam_layers_out", help="Output folder")
    ap.add_argument("--size", type=int, default=352, help="Inference size (H=W)")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--alpha", type=float, default=0.45, help="Overlay blend factor")
    ap.add_argument("--mgpu", action="store_true", help="Checkpoint saved with DataParallel")
    ap.add_argument("--include-1x1", action="store_true", help="Allow 1x1 convs too")
    ap.add_argument("--layers", nargs="+", required=True,
                    help="Exact layer names or filenames (e.g. '034_TB.LE.2.0.out_layers.2_cam').")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else "cpu")

    # model
    model = models.FCBFormer().to(device).eval()
    model = load_checkpoint(model, args.ckpt, mgpu=args.mgpu)

    # transforms (match training)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.size, args.size), antialias=True),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5)),
    ])

    # image
    pil = Image.open(args.image).convert("RGB")
    x0 = tfm(pil).unsqueeze(0).to(device)  # (1,3,H,W)
    base_bgr = cv2.resize(
        cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR),
        (args.size, args.size), interpolation=cv2.INTER_AREA
    )

    # available conv layers
    all_convs = dict(list_conv_layers(model, include_1x1=args.include_1x1))  # name -> module

    # resolve requested layers
    requested_raw = args.layers
    requested = [clean_layer_token(s) for s in requested_raw]

    selected = []
    missing = []
    for r in requested:
        if r in all_convs:
            selected.append((r, all_convs[r]))
        else:
            # try relaxed match (endswith) to be forgiving
            candidates = [n for n in all_convs.keys() if n.endswith(r)]
            if len(candidates) == 1:
                sel = candidates[0]
                selected.append((sel, all_convs[sel]))
            else:
                missing.append((r, candidates[:10]))  # show up to 10 suggestions

    if missing:
        print("\n[WARN] Some requested layers were not matched exactly:")
        for r, cand in missing:
            print(f"  - '{r}' not found.")
            if cand:
                print("    Did you mean (endswith matches)?")
                for c in cand:
                    print(f"      * {c}")
        if not selected:
            raise SystemExit("[ERROR] No valid layers resolved - aborting.")

    print(f"[INFO] Will generate CAMs for {len(selected)} layers:")
    for n,_ in selected:
        print(f"  - {n}")

    # dry run to materialise shapes
    with torch.inference_mode():
        _ = model(x0)

    # iterate over selected layers only
    for idx, (name, layer) in enumerate(selected, 1):
        catcher = _ActGradCatcher(layer)

        x = x0.clone().requires_grad_(True)
        logits = model(x)                  # (1,1,H,W) logits
        prob = torch.sigmoid(logits[:,0])  # (1,H,W)

        # top-1% target for sharper gradients
        k = max(1, prob.numel() // 100)
        score = torch.topk(prob.view(1,-1), k=k, dim=1)[0].mean()

        model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)

        if catcher.activations is None or catcher.gradients is None:
            catcher.close()
            continue

        cam = gradcam_from_last_pass(catcher.activations, catcher.gradients, gamma=0.5)
        cam_up = F.interpolate(cam, size=(args.size, args.size), mode="bilinear", align_corners=False)
        g = cam_up[0,0].detach().cpu().numpy()

        heat = colourise_heatmap(g)   # BGR
        over = overlay(base_bgr, heat, alpha=args.alpha)

        sname = sanitise(name)
        cv2.imwrite(os.path.join(args.out, f"{idx:03d}_{sname}_cam.png"), heat)
        cv2.imwrite(os.path.join(args.out, f"{idx:03d}_{sname}_overlay.png"), over)

        catcher.close()

    print(f"Saved CAMs for {len(selected)} layers to: {args.out}")

if __name__ == "__main__":
    main()
