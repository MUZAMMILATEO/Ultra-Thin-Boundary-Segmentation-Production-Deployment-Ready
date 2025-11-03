
# 🧠 Explainable AI and Vision Transformer for CT Image Segmentation

A complete end-to-end pipeline for CT image segmentation from raw annotated PDF slices to clean, binary masks, model training, explainability (Grad-CAM), and evaluation.
This framework enables reproducible deep-learning-based medical image segmentation with a modular design suitable for both research and clinical prototyping.

![App Screenshot](Images/app_01.png)

---

## ⚙️ 1. Environment Setup

Create the environment:
```bash
conda env create -f environment.yml
conda activate ct-segment
```

If updating (optional) an existing Conda environment causes errors, try:
```bash
CONDA_SOLVER=classic conda env update -f environment.yml
```

## 🧩 2. One-Shot Sanity Check
Verify your installation and dependencies:
```bash
python sanity_check.py
```

## 📥 3. Checkpoints
Download and place the following model checkpoint ([PVTv2-B3](https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b3.pth)) in the project root.

## 📂 4. Dataset Preparation (Optional: if each CT scan is a multiple page annotated pdf file with each page corresponding to a CT slice)

Each annotated PDF corresponds to one patient and should be placed under:
```bash
<root_folder>/dataset/
```

### 🖼️ Convert PDF to PNG

Convert annotated PDFs into high-resolution PNGs:
```bash
python Data_prep/pdf2png_data_builder.py ./dataset --dpi 300
```

📌 __**Note:**__ 300 DPI typically produces images around 2048 × 2048 px, ideal for archival quality, though further resizing may be needed for training.

This generates a structure like:
```bash
dataset/processed/
├── ct_scan_name_01/
│   ├── page_001.png
│   ├── page_002.png
│   └── ...
└── ct_scan_name_02/
    ├── page_001.png
    └── ...

```

### 🧮 Classify Bladder vs Non-Bladder Slices

Separate images containing the bladder region from non-bladder ones and create lightweight metadata (stats.json):

```bash
python Data_prep/classify_data.py ./dataset/processed \
  --red-frac-min 0.001 --red-abs-min 50 --sat-min 80 --val-min 80
```

This produces:
```bash
dataset/processed_classes/
  ├── bladder/
  ├── no_bladder/
  └── manifest_classes.csv
```

### 🩻 Build Masks and Clean Images

Generate binary masks and inpainted (optional: annotation-free) versions of the input CT images:

```bash
python Data_prep/build_masks.py ./dataset/processed_classes/bladder \
  --second-pass --inpaint-radius 4 --second-pass-radius 2 \
  --gray-mode 3ch --median-ksize 3 --mask-mode 3ch
```

Output structure:
```bash
dataset/processed_zgt/
  ├── images/         # cleaned, annotation-free CT slices
  ├── masks/          # binary segmentation masks
  └── manifest_masks.csv
```

## 🧠 5. Model Training

Train the model on the prepared dataset:

```bash
python train.py \
  --dataset MST \
  --data-root /home/khanm2004/toon/FCBFormer/dataset/processed_zgt/
```

## 🔍 6. Grad-CAM Explainability

List all valid output convolutional layers to identify suitable Grad-CAM explainations:

```bash
python gradcam_seg.py \
  --image ./path/to/ct_slice.png \
  --ckpt "./path/to/model.pt" \
  --out ./gradcam_selected \
  --size 352 --device cuda \
  --layers TB.LE.2.0.out_layers.2 TB.SFA.2.0.out_layers.2 TB.SFA.2.1.out_layers.2 PH.1.in_layers
```

💡 These layers lie at key semantic fusion points, making them ideal for clear Grad-CAM visualisation of bladder regions.

## 🧪 7. Prediction

🔹 For a Single Image
```bash
python predict.py \
  --train-dataset MST \
  --image .path/to/image.png \
  --out-dir ./Predictions/single \
  --size 352 --threshold 0.5 --keep-size
```

🔹 For a Folder
```bash
python predict.py \
  --train-dataset MST \
  --test-dataset MST \
  --data-root ./path/to/image/folder/ \
  --out-dir ./Predictions/MST_run1 \
  --size 352 --threshold 0.5
```

## 📊 8. Evaluation

Evaluate predictions on the ground-truth dataset:
```bash
python eval.py \
  --train-dataset MST \
  --test-dataset MST \
  --data-root ./path/to/root/dataset/folder/ \
  --pred-dir ./Predictions/MST_run1 \
  --size 352 \
  --use-split false \
  --csv results/mst_eval.csv
```

---

## Using Docker (Optional)

You can run the segmentation app directly from a Docker container to simplify setup and dependencies.

### 1. Pull the Docker Image
```bash
docker pull khanm2004/khanmctsegment
```

### 2. Update the Startup Script
Open the `start_app.sh` file and edit the following variables to match your local setup:
```bash
IMAGE_NAME=khanm2004/khanmctsegment
VOLUME_MAP="/path/to/pvt_v2_b3.pth:/workspace/pvt_v2_b3.pth:ro"
```
💡 Ensure the model file path `(/path/to/pvt_v2_b3.pth)` points to the correct local directory.

### 3. Run the Application
Start the container by executing:
```bash 
bash start_app.sh
```
This will launch the segmentation web app inside the Docker environment.

### 4. Stop the Container
Once finished, gracefully stop the container with:
```bash
docker stop ct-segment-app
```


## 🙏 Acknowledgements

This framework builds upon and extends prior open-source contributions for medical image segmentation and explainability:

- **[FCBFormer:](https://github.com/ESandML/FCBFormer)** the *Feature Cross-fusion and Boundary refinement Transformer* model for medical image segmentation.  
- **[Grad-CAM:](https://arxiv.org/abs/1610.02391)** *Gradient-weighted Class Activation Mapping* for deep learning interpretability.

All rights and credits for the respective methods belong to their original authors.

---

## 📚 Citation

If you use this repository, pipeline, or part of its codebase, please cite it as follows:

```bibtex
@misc{khan2025ctsegment,
  author       = {Muzammil Khan, Antonius G. de Groot, Erik B. Cornel, Françoise J. Siepel},
  title        = {CT-Segment: An End-to-End Framework for CT Image Segmentation, Explainability and Evaluation},
  year         = {2025},
  institution  = {University of Twente, Robotics and Mechatronics Group; Ziekenhuisgroep Twente (ZGT)},
  url          = {https://github.com/MUZAMMILATEO}
  ```
  
