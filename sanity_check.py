#!/usr/bin/env python3
"""
Environment sanity check for ct-segment
Verifies versions of key libraries and CUDA availability
"""

import torch, torchvision, timm, cv2, sklearn, skimage, tqdm, numpy as np
import pandas as pd
import albumentations
import gradio as gr
import fitz  # PyMuPDF
import PIL
import sys

print("=" * 50)
print("🧠 Environment Sanity Check")
print("=" * 50)

# Core libraries
print("Python:", sys.version)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("timm:", timm.__version__)
print("OpenCV:", cv2.__version__)
print("scikit-learn:", sklearn.__version__)
print("scikit-image:", skimage.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("TQDM:", tqdm.__version__)

# Image libraries
print("Pillow:", PIL.__version__)
print("Albumentations:", albumentations.__version__)

# Misc / I/O / Web
try:
    print("PyMuPDF:", fitz.__doc__.split()[0] if fitz.__doc__ else "Loaded")
except Exception:
    print("PyMuPDF: loaded (doc unavailable)")
print("Gradio:", gr.__version__)

if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))

print("=" * 50)
print("✅ All modules imported successfully!")
print("=" * 50)
