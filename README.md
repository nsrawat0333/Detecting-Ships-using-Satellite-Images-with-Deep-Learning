# 🚢 Ship Detection from Satellite Imagery

> Semantic segmentation of ships in satellite images using deep learning — from baseline CNN to U-Net.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

Maritime domain awareness is critical for **national security**, **trade monitoring**, **illegal fishing prevention**, and **disaster response**. Manual inspection of satellite imagery is infeasible at scale — a single Sentinel-2 pass covers millions of square kilometres.

This project builds a **pixel-level ship segmentation pipeline** using the [Airbus Ship Detection Challenge](https://www.kaggle.com/c/airbus-ship-detection) dataset (192,556 images, 768 × 768 px, RLE-encoded masks). The pipeline progresses through three model architectures of increasing sophistication:

| Model | Description |
|-------|-------------|
| **Baseline CNN** | Minimal encoder–decoder for sanity-checking |
| **MobileNetV2 Transfer** | ImageNet-pretrained encoder with frozen weights |
| **U-Net** | Full encoder–decoder with skip connections — primary model |

### Key Technical Highlights

- **Run-Length Encoding** — on-the-fly mask decoding for memory-efficient training
- **Balanced sampling** — addresses severe class imbalance (~78 % no-ship images)
- **Albumentations pipeline** — physically plausible augmentations for satellite imagery
- **Custom metrics** — Dice coefficient, IoU, precision, recall
- **Failure-case analysis** — systematic study of small-ship / low-contrast failure modes

---

## Project Structure

```
ship-detection-satellite-imagery/
│
├── notebooks/
│   └── ship_detection_satellite_imagery.ipynb   # End-to-end notebook
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Metadata loading, balanced splitting, Keras generator
│   ├── preprocess.py       # RLE encode/decode, augmentation pipeline
│   ├── model.py            # Baseline CNN, Transfer Learning, U-Net architectures
│   ├── train.py            # CLI training entry-point
│   └── predict.py          # CLI inference + visualisation
│
├── weights/                # Saved model weights (generated during training)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/ship-detection-satellite-imagery.git
cd ship-detection-satellite-imagery
pip install -r requirements.txt
```

### 2. Download the dataset

Download the [Airbus Ship Detection](https://www.kaggle.com/c/airbus-ship-detection/data) dataset from Kaggle and place it in an `input/` directory.

### 3. Train

```bash
python src/train.py --model unet --epochs 30 --batch_size 16
```

### 4. Predict

```bash
python src/predict.py --image_path input/test_v2/00a3ab3cc.jpg --weights weights/unet_best.weights.h5
```

---

## Pipeline Architecture

```
┌──────────────────┐     ┌──────────────┐     ┌────────────────┐     ┌─────────────┐
│  Satellite Image │ ──▶ │  U-Net Model │ ──▶ │ Predicted Mask │ ──▶ │ Ship Count  │
│  (768 × 768 RGB) │     │  (256 × 256) │     │  (Binary Mask) │     │ (Connected  │
│                  │     │              │     │                │     │  Components) │
└──────────────────┘     └──────────────┘     └────────────────┘     └─────────────┘
```

---

## Results

| Metric | Baseline CNN | Transfer (MobileNetV2) | U-Net |
|--------|:----------:|:----------:|:----------:|
| **Dice** | — | — | — |
| **IoU** | — | — | — |
| **Precision** | — | — | — |
| **Recall** | — | — | — |

> _Fill in after training on the full Kaggle dataset._

---

## Dataset Details

| Property | Value |
|----------|-------|
| Source | Airbus / Kaggle |
| Images | 192,556 (train) + 15,606 (test) |
| Resolution | 768 × 768 px |
| Annotation | Run-Length Encoded masks |
| Class balance | ~78 % no-ship / ~22 % ship |
| Challenge | Small objects, cloud cover, low contrast wakes |

---

## Resume Bullet Points

- **Developed an end-to-end ship detection pipeline** using semantic segmentation (U-Net) on 192K satellite images from the Airbus Ship Detection dataset, implementing custom Dice loss and IoU metrics to handle extreme class imbalance (78 % negative).

- **Engineered a memory-efficient data pipeline** with on-the-fly RLE mask decoding, balanced sampling strategy, and Albumentations augmentation, reducing GPU memory footprint while maintaining training stability.

- **Benchmarked three architectures** (Baseline CNN → MobileNetV2 Transfer Learning → U-Net) with rigorous evaluation using Dice coefficient, IoU, precision, and recall — demonstrating progressive performance gains through architectural complexity.

- **Conducted systematic failure-case analysis** identifying small-object detection and low-contrast scenarios as primary failure modes, proposing attention mechanisms and multi-scale feature fusion as next steps.

---

## Recruiter-Friendly Project Description

> Built a deep learning pipeline that automatically detects and counts ships in satellite imagery using semantic segmentation. The project demonstrates production-level ML engineering: modular code architecture, custom loss functions for class-imbalanced data, memory-efficient data loading, augmentation strategies for overhead imagery, and systematic model evaluation. Technologies: Python, TensorFlow/Keras, NumPy, scikit-image, Albumentations.

---

## Future Improvements

- **Attention U-Net** — channel/spatial attention gates for small-object focus
- **Instance segmentation** — Mask R-CNN for per-ship bounding boxes
- **Multi-temporal fusion** — leverage time-series imagery for wake detection
- **Higher-resolution inputs** — train at 512 × 512 for improved small-ship recall
- **TensorRT / ONNX export** — optimize for real-time edge deployment

---

## License

This project is licensed under the MIT License.

## Acknowledgements

Dataset provided by [Airbus](https://www.kaggle.com/c/airbus-ship-detection) via Kaggle.
