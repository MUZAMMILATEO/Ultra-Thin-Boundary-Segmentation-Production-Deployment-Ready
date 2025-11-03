#!/usr/bin/env python3
import os, time, cv2, torch, numpy as np, random, glob, re, threading, uuid, shutil, atexit, signal, sys
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torch import nn
import gradio as gr

# ---- your model ----
from Models import models  # expects models.FCBFormer()

# ---------- config ----------
DEFAULT_SIZE = 352
DEFAULT_THR  = 0.5
DEFAULT_CAM_LAYERS = [
    "TB.LE.2.0.out_layers.2",
    "TB.SFA.2.0.out_layers.2",
    "TB.SFA.2.1.out_layers.2",
    "PH.1.out_layers.2",
]
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") # <-- CORRECT
MODEL_CACHE = {}  # key: abs ckpt path -> model

# --- stop/cancel flag ---
stop_flag = threading.Event()

# --- app-local persistent upload dir (avoids /file= serving path) ---
APP_TMP = Path(os.getenv("APP_TMP", "./_uploads")).resolve()
APP_TMP.mkdir(parents=True, exist_ok=True)
print(f"INFO: App temp directory set to: {APP_TMP}") # Added logging

# --------------------- utils ---------------------
def persist_upload(obj, default_suffix="bin"):
    """
    Normalise any Gradio upload variant (binary / bytes / dict / string path) into a real file path.
    Returns a string path on disk.
    """
    if obj is None:
        return None

    # Already a filesystem path?
    if isinstance(obj, str) and os.path.exists(obj):
        return obj

    # Gradio dict (older/newer variants)
    if isinstance(obj, dict):
        # Use existing on-disk path if present
        for k in ("path", "name"):
            p = obj.get(k)
            if isinstance(p, str) and os.path.exists(p):
                return p
        # Write raw payload under 'data'
        data = obj.get("data")
        if isinstance(data, (bytes, bytearray)):
            name = os.path.basename(obj.get("name") or f"upload_{uuid.uuid4().hex}.{default_suffix}")
            dest = APP_TMP / name
            with open(dest, "wb") as h:
                h.write(data)
            return str(dest)

    # Raw binary
    if isinstance(obj, (bytes, bytearray)):
        dest = APP_TMP / f"upload_{uuid.uuid4().hex}.{default_suffix}"
        with open(dest, "wb") as h:
            h.write(obj)
        return str(dest)

    # File-like with .name that exists
    p = getattr(obj, "name", None)
    if isinstance(p, str) and os.path.exists(p):
        return p

    # Fallback (debug aid)
    dest = APP_TMP / f"upload_{uuid.uuid4().hex}.{default_suffix}"
    with open(dest, "wb") as h:
        h.write(bytes(repr(obj), "utf-8"))
    return str(dest)

def load_checkpoint_into(model, ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    new_state = { (k.replace("module.", "", 1) if k.startswith("module.") else k): v
                 for k, v in state.items() }
    model.load_state_dict(new_state, strict=False)
    return model

def get_model(ckpt_path):
    ckpt_path = os.path.abspath(ckpt_path)
    if ckpt_path in MODEL_CACHE:
        return MODEL_CACHE[ckpt_path]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    m = models.FCBFormer().to(DEVICE).eval()
    load_checkpoint_into(m, ckpt_path)
    MODEL_CACHE[ckpt_path] = m
    return m

def infer_transform(size):
    # torchvision 0.10.0 compatibility (no antialias kw)
    try:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((size, size), antialias=True),
            transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
        ])
    except TypeError:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
            transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
        ])

def save_mask(save_dir, stem, mask01):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{stem}_mask.png")
    cv2.imwrite(out_path, (mask01.astype(np.uint8) * 255))
    return out_path

def save_image(save_dir, stem, rgb):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{stem}.png")
    cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out_path

def save_overlay(save_dir, stem, overlay_rgb):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{stem}_overlay.png")
    cv2.imwrite(out_path, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    return out_path

def stem_without_mask(name: str) -> str:
    s = os.path.splitext(os.path.basename(name))[0]
    return s[:-5] if s.endswith("_mask") else s

def sanitise(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)

def list_images_in_folder(folder_path: str, recursive: bool = True):
    folder_path = os.path.abspath(os.path.expanduser(folder_path.strip()))
    pats = []
    if recursive:
        for ext in IMG_EXTS:
            pats.append(os.path.join(folder_path, "**", f"*{ext}"))
    else:
        for ext in IMG_EXTS:
            pats.append(os.path.join(folder_path, f"*{ext}"))
    paths = []
    for p in pats:
        paths.extend(glob.glob(p, recursive=recursive))
    return sorted(paths)

# --------------------- Grad-CAM helpers ---------------------
def get_module_by_name(model: nn.Module, access_string: str):
    cur = model
    for n in access_string.split("."):
        if not hasattr(cur, n):
            raise AttributeError(f"Layer '{access_string}' not found (missing '{n}')")
        cur = getattr(cur, n)
    return cur

class _ActGradCatcher:
    def __init__(self, layer: nn.Module):
        self.activations, self.gradients = None, None
        self.hf = layer.register_forward_hook(self._fwd)
        self.hb = layer.register_full_backward_hook(self._bwd)
    def _fwd(self, m, inp, out): self.activations = out.detach()
    def _bwd(self, m, gin, gout): self.gradients = gout[0].detach()
    def close(self):
        try: self.hf.remove()
        except: pass
        try: self.hb.remove()
        except: pass

def gradcam_from_last_pass(activations, gradients):
    cam = (gradients.mean(dim=(2,3), keepdim=True) * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    B = cam.size(0)
    out = []
    for b in range(B):
        g = cam[b,0]
        g = g - g.min()
        g = g / (g.max() + 1e-6)
        g = g.pow(0.5)
        out.append(g.unsqueeze(0))
    return torch.stack(out, dim=0)  # (B,1,h,w)

def colourise_heatmap(gray_01):
    hm = np.uint8(np.clip(gray_01 * 255.0, 0, 255))
    bgr = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# --------------------- inference (single image) ---------------------
def predict_one_image(
    pil_img: Image.Image,
    model,
    size=DEFAULT_SIZE,
    thr=DEFAULT_THR,
    keep_size=True,
    cam_enabled=False,
    cam_layers=None,
):
    """
    Returns:
      mask_rgb, overlay_rgb, mask01, cam_results(list[(layer, cam_rgb, cam_overlay_rgb)]), error_or_None
    """
    try:
        orig_w, orig_h = pil_img.size
        tfm = infer_transform(size)

        # First pass: normal inference (no grad)
        x = tfm(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)  # (1,3,S,S)
        with torch.no_grad():
            logits = model(x)
            prob   = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred01 = (prob > float(thr)).astype(np.uint8)

        if keep_size:
            pred01 = cv2.resize(pred01, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        # Visuals
        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        heat = cv2.applyColorMap((pred01*255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(heat, 0.45, bgr, 0.55, 0)
        mask_rgb    = cv2.cvtColor(pred01*255, cv2.COLOR_GRAY2RGB)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        # Optional Grad-CAM (second pass WITH grad)
        cam_results = []
        if cam_enabled and cam_layers:
            for lname in cam_layers:
                try:
                    layer = get_module_by_name(model, lname)
                except Exception as e:
                    gr.Warning(f"Layer not found: {lname} ({e})")
                    continue

                catcher = _ActGradCatcher(layer)
                x2 = tfm(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
                x2.requires_grad_(True)
                logits2 = model(x2)
                prob2   = torch.sigmoid(logits2[:, 0])

                # Use mean of top-k scores to make grad signal robust
                k2 = max(1, prob2.numel() // 100)
                score2 = torch.topk(prob2.view(1, -1), k=k2, dim=1)[0].mean()

                model.zero_grad(set_to_none=True)
                score2.backward(retain_graph=False)

                if catcher.activations is None or catcher.gradients is None:
                    catcher.close()
                    continue

                cam = gradcam_from_last_pass(catcher.activations, catcher.gradients)
                cam_up = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)
                g = cam_up[0, 0].detach().cpu().numpy()
                if keep_size:
                    g = cv2.resize(g, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

                cam_rgb = colourise_heatmap(g)
                cam_bgr = cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR)
                cam_overlay = cv2.addWeighted(cam_bgr, 0.45, bgr, 0.55, 0)
                cam_overlay_rgb = cv2.cvtColor(cam_overlay, cv2.COLOR_BGR2RGB)
                cam_results.append((lname, cam_rgb, cam_overlay_rgb))

                catcher.close()

        return mask_rgb, overlay_rgb, pred01, cam_results, None

    except Exception as e:
        return None, None, None, [], str(e)

# --------------------- main predict (files or folder) ---------------------
def run_predict(input_mode, files_list, folder_path, ckpt_input, size, thr, keep_size,
              save_toggle, save_dir, cam_toggle, cam_layers, preview_random, recursive):
    # reset stop flag at start
    stop_flag.clear()
    print("\n--- Starting Prediction ---") # Added logging

    # Checkpoint (binary -> persisted path)
    ckpt_path = persist_upload(ckpt_input, default_suffix="pt")
    print(f"DEBUG: Checkpoint path after persist_upload: {ckpt_path}") # Added logging
    if not ckpt_path or not os.path.exists(ckpt_path):
        print(f"DEBUG: Checkpoint NOT found at {ckpt_path}. Exiting.") # Added logging
        gr.Warning("Please upload a trained checkpoint (.pt).")
        return [], [], "Missing checkpoint.", []

    # Image paths
    img_paths = []
    if input_mode == "Files":
        print("DEBUG: Input mode: Files") # Added logging
        for i, f in enumerate(files_list or []):
            p = persist_upload(f, default_suffix="png")
            print(f"DEBUG: File {i+1} path after persist_upload: {p}") # Added logging
            if p and os.path.exists(p):
                img_paths.append(p)
            else:
                print(f"DEBUG: File {i+1} NOT found at {p}. Skipping.") # Added logging
        if not img_paths:
            gr.Warning("Please add at least one image.")
            return [], [], "No images to process.", []
        print(f"DEBUG: {len(img_paths)} image(s) found from files list.") # Added logging
    else:  # Folder
        print("DEBUG: Input mode: Folder") # Added logging
        folder_path_resolved = os.path.expanduser(folder_path or "")
        print(f"DEBUG: Folder path resolved: {folder_path_resolved}") # Added logging
        if not folder_path_resolved or not os.path.isdir(folder_path_resolved):
            gr.Warning("Please enter a valid folder path containing images.")
            return [], [], "Invalid folder path.", []
        img_paths = list_images_in_folder(folder_path, recursive=bool(recursive))
        if not img_paths:
            msg = f"No images found in: {os.path.abspath(folder_path_resolved)} (recursive={bool(recursive)})"
            gr.Warning(msg)
            return [], [], msg, []
        else:
            examples = "\n".join([os.path.basename(p) for p in img_paths[:5]])
            gr.Info(f"Found {len(img_paths)} image(s). First few:\n{examples}")

    # Load model
    try:
        model = get_model(ckpt_path)
    except Exception as e:
        print(f"ERROR: Model loading failed: {e}") # Added logging
        return [], [], f"Error loading model: {e}", []

    base_gallery, cam_gallery, saved_paths = [], [], []
    t0 = time.time()
    print(f"DEBUG: Starting processing loop for {len(img_paths)} images.") # Added logging

    # Prepare save subfolders (if saving)
    if save_toggle:
        base_save_dir = os.path.abspath(os.path.expanduser(save_dir or "Predictions_app"))
        print(f"DEBUG: Saving enabled. Base directory: {base_save_dir}") # Added logging
        images_dir    = os.path.join(base_save_dir, "images")
        masks_dir     = os.path.join(base_save_dir, "masks")
        overlays_dir  = os.path.join(base_save_dir, "overlays")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(masks_dir, exist_ok=True)
        os.makedirs(overlays_dir, exist_ok=True)
    else:
        base_save_dir = images_dir = masks_dir = overlays_dir = None

    # CAM save dirs (only if saving and CAM enabled)
    cam_dirs = {}
    cam_overlay_dirs = {}
    if save_toggle and cam_toggle and cam_layers:
        for lname in cam_layers:
            s = sanitise(lname)
            cam_dirs[lname] = os.path.join(base_save_dir, "cams", s)
            cam_overlay_dirs[lname] = os.path.join(base_save_dir, "cam_overlays", s)
            os.makedirs(cam_dirs[lname], exist_ok=True)
            os.makedirs(cam_overlay_dirs[lname], exist_ok=True)

    # Decide which single example to preview when in folder mode
    preview_index = 0
    if input_mode == "Folder" and preview_random:
        preview_index = random.randrange(len(img_paths))

    for idx, path in enumerate(img_paths):
        print(f"DEBUG: Processing image {idx+1}/{len(img_paths)}: {os.path.basename(path)}") # Added logging
        # stop check
        if stop_flag.is_set():
            gr.Warning("⛔ Prediction stopped by user.")
            break

        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"ERROR: Failed to open/read image {os.path.basename(path)}: {e}") # Added logging
            gr.Error(f"Failed to open {os.path.basename(path)} → {e}")
            continue

        mask_rgb, overlay_rgb, mask01, cam_results, err = predict_one_image(
            pil, model, size=int(size), thr=float(thr), keep_size=bool(keep_size),
            cam_enabled=bool(cam_toggle), cam_layers=cam_layers or []
        )
        if err:
            print(f"ERROR: Prediction failed for {os.path.basename(path)}: {err}") # Added logging
            gr.Error(f"{os.path.basename(path)} → {err}")
            continue

        # Save outputs
        stem = stem_without_mask(path)
        rgb_np = np.array(pil)
        if save_toggle:
            try:
                save_image(images_dir, stem, rgb_np)
                save_mask(masks_dir, stem, mask01)
                save_overlay(overlays_dir, stem, overlay_rgb)
                if cam_toggle and cam_layers and cam_results:
                    for lname, cam_rgb, cam_overlay_rgb in cam_results:
                        cv2.imwrite(os.path.join(cam_dirs[lname], f"{stem}_cam.png"),
                                    cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(os.path.join(cam_overlay_dirs[lname], f"{stem}_cam_overlay.png"),
                                    cv2.cvtColor(cam_overlay_rgb, cv2.COLOR_RGB2BGR))
                saved_paths.append([os.path.join(masks_dir, f"{stem}_mask.png")])
            except Exception as e:
                print(f"ERROR: Failed to save outputs for {stem}: {e}") # Added logging
                saved_paths.append([f"Failed to save {stem}: {e}"])

        # Add to galleries (show one example in folder mode)
        show_this = True if input_mode == "Files" else (idx == preview_index)
        if show_this:
            bname = os.path.basename(path)
            base_gallery.append((rgb_np,           f"{bname} • original"))
            base_gallery.append((mask_rgb,         f"{bname} • mask"))
            base_gallery.append((overlay_rgb,      f"{bname} • mask overlay"))
            if cam_toggle and cam_layers and cam_results:
                for lname, cam_rgb, cam_overlay_rgb in cam_results:
                    cam_gallery.append((cam_rgb,           f"{bname} • CAM • {lname}"))
                    cam_gallery.append((cam_overlay_rgb, f"{bname} • CAM overlay • {lname}"))

    dt = time.time() - t0
    processed = len(saved_paths) if save_toggle else (idx + 1 if img_paths else 0)
    msg = (
        f"Processed ~{processed} image(s) in {dt:.2f}s on "
        f"{'CUDA' if DEVICE.type=='cuda' else 'CPU'}."
        + (" (Stopped early)" if stop_flag.is_set() else "")
    )
    print(f"--- Prediction Finished ---") # Added logging
    print(msg) # Added logging
    return base_gallery, cam_gallery, msg, saved_paths

def stop_processing():
    stop_flag.set()
    return "🛑 Stop requested. Finishing current image…"

# --------------------- UI (Gradio 3.50.2) ---------------------
with gr.Blocks(title="CT – Binary Segmentation") as demo:
    gr.Markdown(
        """
        # CT – Binary Segmentation
        1. Choose your **checkpoint** (`Model_*.pt`)  
        2. Provide input as **files** or a **folder path** 3. Click **Predict** to preview masks & overlays  
        4. (Optional) Toggle **Save masks** to write to disk (subfolders auto-created)  
        5. (Optional) Toggle **Show Grad-CAM** to visualize explanations from selected layers
        """
    )

    # --- Model & inference config ---
    with gr.Row():
        # robust binary-based uploads (works well in Docker on 3.50.2)
        ckpt = gr.File(label="Checkpoint (.pt)", file_count="single", type="binary", file_types=[".pt"])
        size = gr.Slider(128, 1024, value=DEFAULT_SIZE, step=8, label="Inference size (H=W)")
        thr  = gr.Slider(0.0, 1.0, value=DEFAULT_THR, step=0.01, label="Threshold")
        keep = gr.Checkbox(value=True, label="Keep original resolution")

    # --- Input source: Files vs Folder ---
    with gr.Row():
        input_mode = gr.Radio(choices=["Files", "Folder"], value="Files", label="Input mode")
    with gr.Row(visible=True) as files_row:
        files = gr.File(label="Drop images (PNG/JPG)", file_count="multiple", type="binary", file_types=["image"])
    with gr.Row(visible=False) as folder_row:
        folder_path = gr.Textbox(value="", label="Folder path", placeholder="/home/you/path/to/images")
        preview_random = gr.Checkbox(value=False, label="Preview random example (folder mode)")
        recursive = gr.Checkbox(value=True, label="Search subfolders (recursive)")

    def _toggle_input_rows(mode):
        return (gr.update(visible=(mode=="Files")),
                gr.update(visible=(mode=="Folder")))
    input_mode.change(_toggle_input_rows, inputs=[input_mode], outputs=[files_row, folder_row])

    # --- Saving options ---
    with gr.Row():
        save_toggle = gr.Checkbox(value=False, label="Save masks/overlays (and CAMs) to folder")
        save_dir    = gr.Textbox(value="Predictions_app", label="Base save folder",
                                 placeholder="e.g., /home/you/Predictions_app")

    # --- Grad-CAM options ---
    with gr.Row():
        cam_toggle = gr.Checkbox(value=False, label="Show Grad-CAM (selected layers)")
        cam_layers = gr.CheckboxGroup(choices=DEFAULT_CAM_LAYERS, value=DEFAULT_CAM_LAYERS,
                                      label="Grad-CAM layers (tick to visualize)")

    with gr.Row():
        run_btn  = gr.Button("Predict", variant="primary")
        stop_btn = gr.Button("Stop", variant="stop")

    # --- Split results area (equal widths/heights) ---
    gr.Markdown("### Results")
    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            base_gallery = gr.Gallery(
                label="Segmentation Results (Original, Mask, Overlay)",
                columns=2, height=720, preview=True, show_label=True
            )
        with gr.Column(scale=1):
            cam_gallery  = gr.Gallery(
                label="Explainability (Grad-CAM Heatmaps)",
                columns=2, height=720, preview=True, show_label=True
            )

    log   = gr.Markdown()
    saved = gr.Dataframe(headers=["Saved paths"], datatype=["str"], interactive=False)

    run_btn.click(
        fn=run_predict,
        inputs=[input_mode, files, folder_path, ckpt, size, thr, keep,
                save_toggle, save_dir, cam_toggle, cam_layers, preview_random, recursive],
        outputs=[base_gallery, cam_gallery, log, saved]
    )
    stop_btn.click(fn=stop_processing, inputs=None, outputs=[log])

    # ---- Signature footer ----
    gr.Markdown(
        """
        ---
        **Developed by [Muzammil Khan](https://github.com/MUZAMMILATEO)** 📧 [an.ar54040@gmail.com](mailto:an.ar54040@gmail.com)  
        © 2025 Muzammil Khan — All rights reserved.
        """,
        elem_id="footer",
    )

# --------------------- launch & cleanup ---------------------
def cleanup_uploads():
    if APP_TMP.exists():
        try:
            shutil.rmtree(APP_TMP)
            print(f"🧹 Cleaned up temporary upload folder: {APP_TMP}")
        except Exception as e:
            print(f"⚠️ Failed to clean upload folder: {e}")

# Register cleanup early so it triggers on normal exit or Ctrl+C/TERM
atexit.register(cleanup_uploads)
def _sigterm_handler(signum, frame):
    cleanup_uploads()
    sys.exit(0)
signal.signal(signal.SIGTERM, _sigterm_handler)

# --------------------- launch & cleanup ---------------------
# ... (all your existing cleanup code) ...

def wake_up_server(host, port, delay=5):
    """
    Sends a local HTTP request after a delay to force immediate network binding.
    """
    import requests # New import needed here
    
    # Wait for the server to load the model and start listening
    print(f"INFO: Waiting {delay} seconds for Uvicorn/Gradio to initialize...")
    time.sleep(delay)
    
    url = f"http://{host}:{port}/"
    print(f"INFO: Sending internal wake-up request to {url}")
    try:
        # Use a short timeout to prevent hanging if the server is truly dead
        response = requests.get(url, timeout=1) 
        print(f"INFO: Wake-up successful. Status: {response.status_code}")
    except requests.exceptions.RequestException as e:
        # This is often harmless if the server is still initializing
        print(f"WARN: Wake-up request failed (server may still be starting): {e}")
    except Exception as e:
        print(f"ERROR: Wake-up check failed unexpectedly: {e}")

if __name__ == "__main__":
    # Define host and port from environment variables
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8080"))
    
    # --- Start the wake-up thread ---
    # We call this in a daemon thread so it runs in the background 
    # and doesn't block the main Gradio launch thread.
    wake_thread = threading.Thread(target=wake_up_server, 
                                   args=("127.0.0.1", PORT, 10), # Target localhost/127.0.0.1
                                   daemon=True)
    wake_thread.start()
    
    # --- Launch Gradio ---
    demo.launch(
        server_name=HOST,
        server_port=PORT,
        show_error=True,
    )