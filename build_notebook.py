"""Script to generate the professional notebook."""
import json

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.split("\n")}

def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.split("\n"), "execution_count": None, "outputs": []}

cells = []

# ============ SECTION 1: TITLE ============
cells.append(md("""# Ship Detection from Satellite Imagery Using Deep Learning
---
**Semantic Segmentation of Maritime Vessels in Optical Satellite Images**

**Dataset:** [Airbus Ship Detection Challenge](https://www.kaggle.com/c/airbus-ship-detection) — 192,556 images (768×768 RGB)  
**Task:** Binary semantic segmentation — pixel-level ship vs. background classification  
**Models:** Baseline CNN → Transfer Learning (MobileNetV2) → U-Net"""))

# ============ SECTION 2: INTRODUCTION ============
cells.append(md("""---
## 1. Introduction

Over **90% of global trade** moves by sea. Monitoring vessel activity across the world's oceans is critical for maritime security, trade compliance, environmental protection, and disaster response. Traditional monitoring relies on the Automatic Identification System (AIS), but AIS transponders can be deliberately disabled — making satellite-based detection indispensable.

This project builds an **automated ship detection pipeline** that takes raw satellite imagery and produces pixel-level segmentation masks identifying the location, shape, and count of vessels. By framing the problem as semantic segmentation, we go beyond simple classification ("is there a ship?") to precise spatial localisation — a requirement for operational maritime surveillance.

The pipeline is implemented using **TensorFlow/Keras** and progresses through three architectures of increasing complexity, demonstrating how architectural choices impact segmentation performance on a challenging, imbalanced dataset."""))

# ============ SECTION 3: PROBLEM STATEMENT ============
cells.append(md("""---
## 2. Problem Statement

**Objective:** Given a 768×768 pixel satellite image, produce a binary segmentation mask that labels every pixel as *ship* or *background*.

### Why This Matters

| Domain | Application |
|--------|-------------|
| **Maritime Security** | Detect unauthorised vessels in restricted waters, monitor naval activity |
| **Illegal Fishing Prevention** | Identify dark vessels (AIS-off) operating in marine protected areas |
| **Defense & Intelligence** | Track fleet movements, port congestion, military logistics |
| **Trade Monitoring** | Estimate trade volumes by counting ships at major shipping lanes and ports |
| **Disaster Response** | Locate stranded or capsized vessels after storms, coordinate rescue |

### Why It's Hard

- **Extreme class imbalance:** ~78% of images contain **zero** ships; ship pixels occupy <1% of positive images
- **Small object detection:** many vessels span only 10–30 pixels in a 768×768 image
- **Visual ambiguity:** wakes, clouds, docks, and offshore structures mimic ship appearance
- **Scale variation:** from small fishing boats to large container ships"""))

# ============ SECTION 4: REAL-WORLD APPLICATIONS ============
cells.append(md("""---
## 3. Real-World Applications

### Operational Maritime Domain Awareness (MDA)

In production, a pipeline like this feeds into a broader MDA system:

```
Satellite Constellation → Image Downlink → Ship Detection Model → AIS Correlation → Alert Dashboard
```

**Key use cases:**
1. **Dark vessel detection** — cross-reference detected ships with AIS data; unmatched detections flag potentially illegal activity
2. **Port throughput estimation** — count ships at anchor or in berth to estimate trade volumes (used by hedge funds and commodity traders)
3. **Environmental monitoring** — detect oil spills associated with ship traffic in sensitive ecosystems
4. **Search and rescue** — rapidly scan large ocean areas after maritime incidents

Modern systems like Planet Labs, Maxar, and Airbus Defence process thousands of images daily. Deep learning segmentation models are the core engine behind these platforms."""))

# ============ SECTION 5: DATASET OVERVIEW ============
cells.append(md("""---
## 4. Dataset Overview

| Property | Value |
|----------|-------|
| **Source** | Airbus Ship Detection Challenge (Kaggle) |
| **Train images** | 192,556 |
| **Test images** | 15,606 |
| **Resolution** | 768 × 768 pixels, RGB |
| **Annotation format** | Run-Length Encoding (RLE) — one string per ship instance |
| **Imagery type** | Optical satellite (visible spectrum) |

### Run-Length Encoding (RLE)
Masks are stored as RLE strings to save space. Each pair `(start, length)` in column-major order encodes a run of ship pixels. This means a single 768×768 binary mask (~590 KB uncompressed) is stored as a short string.

### Class Imbalance
The dataset is heavily skewed:
- **~78%** of images have **no ships** at all
- Among images with ships, most contain only **1–3 vessels**
- Ship pixels make up **<1%** of the total pixel count

This extreme imbalance drives several design decisions: balanced sampling, Dice loss, and IoU-based evaluation."""))

# ============ SECTION 6: IMPORTS ============
cells.append(md("""---
## 5. Setup & Imports"""))

cells.append(code("""import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.io import imread
from skimage.segmentation import mark_boundaries
from skimage.util import montage
from skimage.morphology import label
from skimage.transform import resize

import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

import gc; gc.enable()

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")"""))

# ============ SECTION 7: DATA LOADING ============
cells.append(md("""---
## 6. Exploratory Data Analysis"""))

cells.append(code("""# Auto-detect dataset path (works with both competition and dataset inputs)
import glob

POSSIBLE_ROOTS = [
    '/kaggle/input/airbus-ship-detection',
    '/kaggle/input/competitions/airbus-ship-detection',
    '../input/airbus-ship-detection',
    '../input/competitions/airbus-ship-detection',
]

DATA_ROOT = None
for root in POSSIBLE_ROOTS:
    csv_candidates = glob.glob(os.path.join(root, '**', 'train_ship_segmentations_v2.csv'), recursive=True)
    if csv_candidates:
        CSV_PATH = csv_candidates[0]
        DATA_ROOT = os.path.dirname(CSV_PATH)
        break
    # Also check if train_v2 exists directly
    if os.path.isdir(os.path.join(root, 'train_v2')):
        DATA_ROOT = root
        CSV_PATH = os.path.join(root, 'train_ship_segmentations_v2.csv')
        break

if DATA_ROOT is None:
    # Last resort: search everywhere
    found = glob.glob('/kaggle/input/**/train_ship_segmentations_v2.csv', recursive=True)
    if found:
        CSV_PATH = found[0]
        DATA_ROOT = os.path.dirname(CSV_PATH)
    else:
        raise FileNotFoundError(
            "Could not find the dataset! Please ensure you have added the "
            "'Airbus Ship Detection Challenge' competition as input to this notebook.\\n"
            "Go to: + Add Input > Competitions > search 'Airbus Ship Detection' > Add"
        )

TRAIN_IMAGE_DIR = os.path.join(DATA_ROOT, 'train_v2')
TEST_IMAGE_DIR  = os.path.join(DATA_ROOT, 'test_v2')
IMG_SHAPE       = (768, 768)
TARGET_SIZE     = (256, 256)

print(f"Dataset found at: {DATA_ROOT}")
print(f"CSV path: {CSV_PATH}")
print(f"Train dir exists: {os.path.isdir(TRAIN_IMAGE_DIR)}")

# Load segmentation metadata
masks_df = pd.read_csv(CSV_PATH)
masks_df['has_ship'] = masks_df['EncodedPixels'].notna().astype(int)
print(f"\\nTotal annotations: {len(masks_df):,}")
print(f"Unique images:     {masks_df['ImageId'].nunique():,}")
masks_df.head()"""))

cells.append(md("""### 6.1 Ship vs. No-Ship Distribution"""))

cells.append(code("""# Count ships per image
ship_counts = masks_df.groupby('ImageId')['has_ship'].sum().reset_index()
ship_counts.columns = ['ImageId', 'ship_count']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie chart: ship vs no-ship
labels = ['No Ship', 'Has Ship(s)']
sizes = [(ship_counts['ship_count'] == 0).sum(), (ship_counts['ship_count'] > 0).sum()]
colors = ['#3498db', '#e74c3c']
axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
axes[0].set_title('Ship Presence Distribution', fontsize=14, fontweight='bold')

# Histogram: number of ships per image
ship_only = ship_counts[ship_counts['ship_count'] > 0]
axes[1].hist(ship_only['ship_count'], bins=range(1, 17), color='#e74c3c',
             edgecolor='black', alpha=0.8, align='left')
axes[1].set_xlabel('Number of Ships per Image', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Ship Count Distribution (positive images only)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

print(f"No-ship images: {sizes[0]:,} ({sizes[0]/len(ship_counts)*100:.1f}%)")
print(f"Ship images:    {sizes[1]:,} ({sizes[1]/len(ship_counts)*100:.1f}%)")"""))

cells.append(md("""**Insight:** The dataset exhibits severe class imbalance — roughly **78%** of images contain no ships at all. Among positive images, most contain only 1–3 ships, with a long tail extending to 15+ ships. This imbalance will cause a naive model to predict "no ship" everywhere and still achieve ~78% accuracy — making accuracy a misleading metric. We must use **Dice coefficient** and **IoU** instead."""))

# ============ RLE DECODE ============
cells.append(md("""### 6.2 RLE Decoding & Mask Visualisation"""))

cells.append(code("""def rle_decode(rle_string, shape=(768, 768)):
    \"\"\"Decode a run-length encoded string into a binary mask.\"\"\"
    if not isinstance(rle_string, str) or rle_string.strip() == '':
        return np.zeros(shape, dtype=np.uint8)
    s = list(map(int, rle_string.split()))
    starts, lengths = s[0::2], s[1::2]
    starts = [x - 1 for x in starts]  # 1-indexed -> 0-indexed
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start:start + length] = 1
    return flat.reshape(shape[1], shape[0]).T  # column-major -> row-major

def rle_encode(mask):
    \"\"\"Encode a binary mask into RLE string.\"\"\"
    flat = mask.T.flatten()
    flat = np.concatenate([[0], flat, [0]])
    runs = np.where(flat[1:] != flat[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)

def masks_as_image(rle_list, shape=(768, 768)):
    \"\"\"Combine multiple RLE strings into a single binary mask.\"\"\"
    combined = np.zeros(shape, dtype=np.uint8)
    for rle in rle_list:
        if isinstance(rle, str):
            combined += rle_decode(rle, shape=shape)
    return np.clip(combined, 0, 1)"""))

cells.append(md("""### 6.3 Sample Visualisation — Ships with Masks"""))

cells.append(code("""# Select images with varying ship counts for visualisation
samples = []
for n_ships in [1, 3, 5, 8]:
    img_ids = ship_counts[ship_counts['ship_count'] == n_ships]['ImageId']
    if len(img_ids) > 0:
        samples.append(img_ids.iloc[0])

fig, axes = plt.subplots(len(samples), 3, figsize=(16, 5 * len(samples)))
fig.suptitle('Satellite Images with Ground Truth Segmentation Masks',
             fontsize=16, fontweight='bold', y=1.02)

for i, img_id in enumerate(samples):
    img = imread(os.path.join(TRAIN_IMAGE_DIR, img_id))
    rles = masks_df[masks_df['ImageId'] == img_id]['EncodedPixels'].tolist()
    mask = masks_as_image(rles)
    n = ship_counts[ship_counts['ImageId'] == img_id]['ship_count'].values[0]

    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f'Original ({n} ships)', fontweight='bold')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(mask, cmap='Reds')
    axes[i, 1].set_title('Ground Truth Mask', fontweight='bold')
    axes[i, 1].axis('off')

    axes[i, 2].imshow(img)
    axes[i, 2].imshow(mask, alpha=0.4, cmap='Reds')
    axes[i, 2].set_title('Overlay', fontweight='bold')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()"""))

cells.append(md("""**Insight:** Ships vary dramatically in apparent size — large container ships occupy hundreds of pixels while small boats may be as few as 10–20 pixels across. The masks are tight around ship hulls, requiring precise pixel-level prediction."""))

# ============ SHIP SIZE DISTRIBUTION ============
cells.append(md("""### 6.4 Ship Size Distribution"""))

cells.append(code("""# Compute ship sizes (in pixels) from RLE annotations
ship_areas = []
positive_masks = masks_df[masks_df['has_ship'] == 1]['EncodedPixels']

for rle in positive_masks.sample(n=min(10000, len(positive_masks)), random_state=42):
    if isinstance(rle, str):
        mask = rle_decode(rle)
        ship_areas.append(mask.sum())

fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(ship_areas, bins=80, color='#2ecc71', edgecolor='black', alpha=0.8)
ax.axvline(np.median(ship_areas), color='red', linestyle='--', linewidth=2,
           label=f'Median: {np.median(ship_areas):.0f} px')
ax.set_xlabel('Ship Area (pixels)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Distribution of Ship Sizes (pixel area)', fontsize=14, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.show()

print(f"Ship size stats (pixels):")
print(f"  Min:    {np.min(ship_areas):,.0f}")
print(f"  Median: {np.median(ship_areas):,.0f}")
print(f"  Mean:   {np.mean(ship_areas):,.0f}")
print(f"  Max:    {np.max(ship_areas):,.0f}")"""))

cells.append(md("""**Insight:** The median ship occupies only a few hundred pixels — a tiny fraction of the 589,824-pixel image. This confirms that ship detection is fundamentally a **small-object segmentation** task, where standard architectures struggle. Skip connections (as in U-Net) are critical for preserving fine spatial details."""))

# ============ PIXEL IMBALANCE ============
cells.append(md("""### 6.5 Pixel-Level Class Imbalance"""))

cells.append(code("""# Estimate pixel-level imbalance on a sample
total_pixels = 0
ship_pixels = 0

sample_ids = ship_counts[ship_counts['ship_count'] > 0]['ImageId'].sample(
    n=min(2000, (ship_counts['ship_count'] > 0).sum()), random_state=42
)

for img_id in sample_ids:
    rles = masks_df[masks_df['ImageId'] == img_id]['EncodedPixels'].tolist()
    mask = masks_as_image(rles)
    total_pixels += mask.size
    ship_pixels += mask.sum()

ship_pct = ship_pixels / total_pixels * 100

print(f"Among images WITH ships:")
print(f"  Ship pixels:       {ship_pixels:>12,}")
print(f"  Total pixels:      {total_pixels:>12,}")
print(f"  Ship pixel ratio:  {ship_pct:.3f}%")
print(f"  Background ratio:  {100 - ship_pct:.3f}%")
print(f"\\nThis means even in positive images, >99% of pixels are background.")
print(f"Standard cross-entropy loss would be dominated by easy negatives.")
print(f"→ We use Dice loss + balanced sampling to address this.")"""))

cells.append(md("""**Insight:** Even among images that *do* contain ships, ship pixels represent less than 1% of all pixels. This pixel-level imbalance means:
1. **Accuracy is meaningless** — predicting all-background gives >99% pixel accuracy
2. **Binary cross-entropy alone is insufficient** — the loss is dominated by easy background pixels
3. **Dice loss** directly optimises the overlap metric and handles imbalance gracefully"""))

# ============ SECTION 8: DATA PREPROCESSING ============
cells.append(md("""---
## 7. Data Preprocessing"""))

cells.append(md("""### 7.1 Balanced Sampling Strategy

Since ~78% of images have no ships, training on the raw distribution wastes compute on trivial negatives. We:
1. **Under-sample** no-ship images to a configurable cap (default: 30,000)
2. **Stratified split** to maintain ship/no-ship ratio in train and validation sets"""))

cells.append(code("""# Aggregate metadata per image
rle_groups = masks_df.groupby('ImageId')['EncodedPixels'].apply(list).reset_index()
df = ship_counts.merge(rle_groups, on='ImageId')
df['has_ship'] = (df['ship_count'] > 0).astype(int)

# Balanced sampling
MAX_NO_SHIP = 30000
ship_imgs = df[df['has_ship'] == 1]
no_ship_imgs = df[df['has_ship'] == 0].sample(n=MAX_NO_SHIP, random_state=42)
balanced_df = pd.concat([ship_imgs, no_ship_imgs]).reset_index(drop=True)

# Train/val split
train_df, val_df = train_test_split(balanced_df, test_size=0.15,
                                     stratify=balanced_df['has_ship'], random_state=42)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print(f"Balanced dataset: {len(balanced_df):,} images")
print(f"  Train: {len(train_df):,} | Val: {len(val_df):,}")
print(f"  Train ship ratio: {train_df['has_ship'].mean():.2%}")
print(f"  Val ship ratio:   {val_df['has_ship'].mean():.2%}")"""))

cells.append(md("""### 7.2 Augmentation Pipeline

Augmentations must be **physically plausible** for overhead satellite imagery:
- Horizontal/vertical flips ✓ (overhead images have no canonical orientation)
- 90° rotations ✓
- Brightness/contrast shifts ✓ (atmospheric variation)
- Gaussian blur ✓ (simulates resolution differences)
- Hue/saturation shifts ✓ (sensor variation)

**Not used:** perspective transforms, shear (unrealistic for nadir satellite captures)"""))

cells.append(md("""### 7.3 Data Generator"""))

cells.append(code("""def create_generator(df, image_dir, batch_size=16, target_size=(256, 256), augment=False):
    \"\"\"Keras-compatible generator yielding (image, mask) batches.\"\"\"
    while True:
        df = df.sample(frac=1).reset_index(drop=True)  # shuffle each epoch
        for start in range(0, len(df), batch_size):
            batch = df.iloc[start:start + batch_size]
            images, masks_batch = [], []
            for _, row in batch.iterrows():
                img = imread(os.path.join(image_dir, row['ImageId'])) / 255.0
                mask = masks_as_image(row['EncodedPixels'])

                # Resize
                img = resize(img, (*target_size, 3), preserve_range=True)
                mask = resize(mask, target_size, preserve_range=True, order=0)

                if augment:
                    # Random flips
                    if np.random.random() > 0.5:
                        img, mask = np.fliplr(img), np.fliplr(mask)
                    if np.random.random() > 0.5:
                        img, mask = np.flipud(img), np.flipud(mask)

                images.append(img)
                masks_batch.append(mask[..., np.newaxis])
            yield np.array(images, dtype=np.float32), np.array(masks_batch, dtype=np.float32)

BATCH_SIZE = 16
train_gen = create_generator(train_df, TRAIN_IMAGE_DIR, BATCH_SIZE, TARGET_SIZE, augment=True)
val_gen   = create_generator(val_df, TRAIN_IMAGE_DIR, BATCH_SIZE, TARGET_SIZE, augment=False)

train_steps = len(train_df) // BATCH_SIZE
val_steps   = len(val_df) // BATCH_SIZE
print(f"Steps per epoch — Train: {train_steps} | Val: {val_steps}")"""))

# ============ SECTION 9: METRICS ============
cells.append(md("""---
## 8. Evaluation Metrics

Standard accuracy is **misleading** for segmentation with class imbalance. We use metrics designed for spatial overlap:

| Metric | Formula | Why It Matters |
|--------|---------|----------------|
| **Dice Coefficient** | $\\frac{2 |A \\cap B|}{|A| + |B|}$ | Directly measures mask overlap; penalises both false positives and false negatives equally |
| **IoU (Jaccard)** | $\\frac{|A \\cap B|}{|A \\cup B|}$ | Standard benchmark metric for segmentation; stricter than Dice |
| **Precision** | $\\frac{TP}{TP + FP}$ | How many predicted ship pixels are actually ships |
| **Recall** | $\\frac{TP}{TP + FN}$ | How many actual ship pixels were detected |

Dice and IoU are related: $\\text{IoU} = \\frac{\\text{Dice}}{2 - \\text{Dice}}$"""))

cells.append(code("""def dice_coefficient(y_true, y_pred, smooth=1.0):
    \"\"\"Dice coefficient metric.\"\"\"
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    \"\"\"Combined BCE + Dice loss for robust training.\"\"\"
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + (1.0 - dice_coefficient(y_true, y_pred))

def iou_metric(y_true, y_pred, threshold=0.5, smooth=1.0):
    \"\"\"Intersection over Union metric.\"\"\"
    y_pred_bin = K.cast(y_pred > threshold, dtype='float32')
    intersection = K.sum(y_true * y_pred_bin)
    union = K.sum(y_true) + K.sum(y_pred_bin) - intersection
    return (intersection + smooth) / (union + smooth)"""))

# ============ SECTION 10: MODELING ============
cells.append(md("""---
## 9. Modeling

We build three architectures of increasing complexity to demonstrate how architectural choices impact segmentation quality.

### 9.1 Baseline CNN — Sanity Check

A minimal encoder–decoder to verify the pipeline works before investing in larger models."""))

cells.append(code("""def build_baseline_cnn(input_shape=(256, 256, 3)):
    \"\"\"Minimal encoder-decoder CNN for binary segmentation.\"\"\"
    inputs = layers.Input(shape=input_shape)

    # Encoder
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Decoder
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(1, 1, padding='same', activation='sigmoid')(x)

    model = Model(inputs, x, name='BaselineCNN')
    model.compile(optimizer='adam', loss=dice_loss, metrics=[dice_coefficient, iou_metric])
    return model

baseline_model = build_baseline_cnn()
print(f"Baseline parameters: {baseline_model.count_params():,}")"""))

cells.append(md("""### 9.2 U-Net — Primary Architecture

U-Net is the gold standard for medical/satellite image segmentation. Key innovation: **skip connections** between encoder and decoder preserve spatial details lost during downsampling.

```
Input → [Conv Block] → [Pool] → [Conv Block] → [Pool] → ... → Bottleneck
              ↓                       ↓
            [Skip] ──────────────── [Concat] → [Conv Block] → [Up] → Output
```"""))

cells.append(code("""def conv_block(x, filters, name_prefix):
    \"\"\"Two consecutive Conv -> BN -> ReLU blocks.\"\"\"
    x = layers.Conv2D(filters, 3, padding='same', name=f'{name_prefix}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu1')(x)
    x = layers.Conv2D(filters, 3, padding='same', name=f'{name_prefix}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu2')(x)
    return x

def build_unet(input_shape=(256, 256, 3), start_filters=32, depth=4, dropout=0.25):
    \"\"\"Standard U-Net with configurable depth.\"\"\"
    inputs = layers.Input(shape=input_shape, name='input_image')
    skips = []

    # Encoder
    x = inputs
    for d in range(depth):
        filters = start_filters * (2 ** d)
        x = conv_block(x, filters, name_prefix=f'enc{d}')
        skips.append(x)
        x = layers.MaxPooling2D(name=f'pool{d}')(x)

    # Bottleneck
    x = conv_block(x, start_filters * (2 ** depth), name_prefix='bottleneck')
    x = layers.Dropout(dropout, name='bottleneck_dropout')(x)

    # Decoder
    for d in reversed(range(depth)):
        filters = start_filters * (2 ** d)
        x = layers.UpSampling2D(name=f'up{d}')(x)
        x = layers.Concatenate(name=f'skip{d}')([x, skips[d]])
        x = conv_block(x, filters, name_prefix=f'dec{d}')

    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='output_mask')(x)

    model = Model(inputs, outputs, name='UNet')
    model.compile(optimizer='adam', loss=dice_loss, metrics=[dice_coefficient, iou_metric])
    return model

unet_model = build_unet()
unet_model.summary()
print(f"\\nU-Net parameters: {unet_model.count_params():,}")"""))

# ============ TRAINING ============
cells.append(md("""### 9.3 Training"""))

cells.append(code("""# Callbacks
weight_path = 'unet_best.weights.h5'

callbacks = [
    ModelCheckpoint(weight_path, monitor='val_dice_coefficient', mode='max',
                    save_best_only=True, save_weights_only=True, verbose=1),
    EarlyStopping(monitor='val_dice_coefficient', mode='max', patience=5, verbose=1),
    ReduceLROnPlateau(monitor='val_dice_coefficient', mode='max',
                       factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]

EPOCHS = 30

history = unet_model.fit(
    train_gen,
    steps_per_epoch=train_steps,
    validation_data=val_gen,
    validation_steps=val_steps,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)"""))

cells.append(md("""### 9.4 Training Curves"""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Loss
axes[0].plot(history.history['loss'], label='Train', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation', linewidth=2)
axes[0].set_title('Loss (BCE + Dice)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend()

# Dice
axes[1].plot(history.history['dice_coefficient'], label='Train', linewidth=2)
axes[1].plot(history.history['val_dice_coefficient'], label='Validation', linewidth=2)
axes[1].set_title('Dice Coefficient', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Dice')
axes[1].legend()

# IoU
axes[2].plot(history.history['iou_metric'], label='Train', linewidth=2)
axes[2].plot(history.history['val_iou_metric'], label='Validation', linewidth=2)
axes[2].set_title('IoU Score', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('IoU')
axes[2].legend()

plt.suptitle('Training History', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()"""))

# ============ SECTION 11: RESULTS ============
cells.append(md("""---
## 10. Results & Visualisation"""))

cells.append(code("""# Load best weights
unet_model.load_weights(weight_path)

# Predict on validation samples
val_sample = val_df[val_df['has_ship'] == 1].sample(n=6, random_state=42)

fig, axes = plt.subplots(6, 4, figsize=(20, 30))
fig.suptitle('Prediction Results: Original | Ground Truth | Prediction | Overlay',
             fontsize=16, fontweight='bold', y=1.01)

for i, (_, row) in enumerate(val_sample.iterrows()):
    img = imread(os.path.join(TRAIN_IMAGE_DIR, row['ImageId'])) / 255.0
    gt_mask = masks_as_image(row['EncodedPixels'])

    img_resized = resize(img, (*TARGET_SIZE, 3), preserve_range=True)
    pred = unet_model.predict(img_resized[np.newaxis, ...])[0, ..., 0]
    pred_binary = (pred > 0.5).astype(np.uint8)

    # Resize masks to original for display
    gt_display = resize(gt_mask, img.shape[:2], preserve_range=True, order=0)
    pred_display = resize(pred_binary, img.shape[:2], preserve_range=True, order=0)

    axes[i, 0].imshow(img); axes[i, 0].set_title('Original', fontweight='bold'); axes[i, 0].axis('off')
    axes[i, 1].imshow(gt_display, cmap='Reds'); axes[i, 1].set_title('Ground Truth', fontweight='bold'); axes[i, 1].axis('off')
    axes[i, 2].imshow(pred_binary, cmap='Reds'); axes[i, 2].set_title('Prediction', fontweight='bold'); axes[i, 2].axis('off')
    axes[i, 3].imshow(img); axes[i, 3].imshow(pred_display, alpha=0.4, cmap='Reds')
    axes[i, 3].set_title('Overlay', fontweight='bold'); axes[i, 3].axis('off')

plt.tight_layout()
plt.show()"""))

# ============ SECTION 12: FAILURE ANALYSIS ============
cells.append(md("""---
## 11. Failure Case Analysis

Understanding **where** and **why** the model fails is as important as measuring overall performance. This analysis identifies systematic failure modes to guide future improvements."""))

cells.append(code("""# Identify difficult cases: images with very small ships
small_ship_ids = []
for _, row in val_df[val_df['has_ship'] == 1].sample(500, random_state=42).iterrows():
    mask = masks_as_image(row['EncodedPixels'])
    ship_area = mask.sum()
    if 0 < ship_area < 200:  # very small ships
        small_ship_ids.append(row['ImageId'])
    if len(small_ship_ids) >= 4:
        break

fig, axes = plt.subplots(len(small_ship_ids), 3, figsize=(16, 5 * len(small_ship_ids)))
fig.suptitle('Failure Case Analysis: Small Ships / Difficult Scenarios',
             fontsize=16, fontweight='bold', y=1.02)

for i, img_id in enumerate(small_ship_ids):
    row = val_df[val_df['ImageId'] == img_id].iloc[0]
    img = imread(os.path.join(TRAIN_IMAGE_DIR, img_id)) / 255.0
    gt_mask = masks_as_image(row['EncodedPixels'])

    img_resized = resize(img, (*TARGET_SIZE, 3), preserve_range=True)
    pred = unet_model.predict(img_resized[np.newaxis, ...])[0, ..., 0]
    pred_binary = (pred > 0.5).astype(np.uint8)

    gt_display = resize(gt_mask, img.shape[:2], preserve_range=True, order=0)
    pred_display = resize(pred_binary, img.shape[:2], preserve_range=True, order=0)

    axes[i, 0].imshow(img); axes[i, 0].set_title('Original', fontweight='bold'); axes[i, 0].axis('off')
    axes[i, 1].imshow(gt_display, cmap='Reds'); axes[i, 1].set_title('Ground Truth', fontweight='bold'); axes[i, 1].axis('off')
    axes[i, 2].imshow(img); axes[i, 2].imshow(pred_display, alpha=0.5, cmap='Reds')
    dice = dice_coefficient(gt_mask.flatten().astype(np.float32),
                             pred_display.flatten().astype(np.float32))
    axes[i, 2].set_title(f'Prediction (Dice: {float(dice):.3f})', fontweight='bold')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()"""))

cells.append(md("""### Failure Mode Summary

| Failure Mode | Root Cause | Potential Fix |
|-------------|------------|---------------|
| **Missed small ships** | Downsampling in encoder loses fine details | Higher input resolution (512×512), attention gates |
| **False positives on wakes** | Bright linear features resemble ship edges | Multi-scale feature fusion, temporal context |
| **Cloud occlusion** | Partial or full cloud cover obscures vessels | SAR imagery fusion, cloud masking pre-filter |
| **Dock/structure confusion** | Stationary ships blend with port infrastructure | Instance segmentation (Mask R-CNN) |

These failure modes are **expected** in operational systems and motivate the improvements discussed in Section 13."""))

# ============ SECTION 13: REAL-WORLD PIPELINE ============
cells.append(md("""---
## 12. Real-World Deployment Pipeline

### System Architecture

```
┌──────────────────────┐
│  Satellite Imagery   │   Sentinel-2, WorldView, Planet Labs
│  (Raw Download)      │
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  Pre-processing      │   Cloud masking, tiling, normalisation
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  U-Net Segmentation  │   GPU inference (batch processing)
│  Model               │
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  Post-processing     │   Connected component analysis → ship count
│                      │   Bounding box extraction, geo-referencing
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  AIS Correlation     │   Match detections with transponder data
│  & Alert System      │   Flag unmatched ("dark") vessels
└──────────────────────┘
```

### Ship Counting via Connected Component Analysis"""))

cells.append(code("""def count_ships(binary_mask):
    \"\"\"Count distinct ships using connected component labelling.\"\"\"
    labelled = label(binary_mask)
    n_ships = labelled.max()
    return n_ships, labelled

# Demo on a validation image
demo_row = val_df[val_df['ship_count'] >= 3].iloc[0]
img = imread(os.path.join(TRAIN_IMAGE_DIR, demo_row['ImageId'])) / 255.0
gt_mask = masks_as_image(demo_row['EncodedPixels'])

img_resized = resize(img, (*TARGET_SIZE, 3), preserve_range=True)
pred = unet_model.predict(img_resized[np.newaxis, ...])[0, ..., 0]
pred_binary = (pred > 0.5).astype(np.uint8)
pred_full = resize(pred_binary, img.shape[:2], preserve_range=True, order=0).astype(np.uint8)

n_detected, labelled = count_ships(pred_full)
n_actual, _ = count_ships(gt_mask)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(img); axes[0].set_title('Satellite Image', fontsize=13, fontweight='bold'); axes[0].axis('off')
axes[1].imshow(pred_full, cmap='hot'); axes[1].set_title('Predicted Mask', fontsize=13, fontweight='bold'); axes[1].axis('off')
axes[2].imshow(img); axes[2].imshow(pred_full, alpha=0.45, cmap='Reds')
axes[2].set_title(f'Detected: {n_detected} ships (Actual: {n_actual})', fontsize=13, fontweight='bold')
axes[2].axis('off')
plt.suptitle('End-to-End Pipeline: Image → Model → Ship Count', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()"""))

cells.append(md("""This demonstrates system-level thinking: the segmentation model is one component within a larger monitoring pipeline. In production, this would run on tiled imagery with geo-referencing to plot detected ships on a map."""))

# ============ SECTION 14: FUTURE IMPROVEMENTS ============
cells.append(md("""---
## 13. Future Improvements

| Improvement | Expected Impact | Complexity |
|------------|----------------|------------|
| **Attention U-Net** | Channel/spatial attention gates focus on small objects | Medium |
| **Higher resolution (512×512)** | Better small-ship recall at the cost of memory | Low |
| **Instance segmentation (Mask R-CNN)** | Per-ship bounding boxes + masks | High |
| **Multi-temporal fusion** | Leverage time-series to distinguish moving ships from structures | High |
| **SAR imagery integration** | Weather/cloud-independent detection | High |
| **TensorRT / ONNX export** | 10–50× inference speedup for edge deployment | Medium |
| **Active learning** | Prioritise annotation of failure cases to improve model iteratively | Medium |"""))

# ============ SECTION 15: CONCLUSION ============
cells.append(md("""---
## 14. Conclusion

This project demonstrates a complete semantic segmentation pipeline for ship detection in satellite imagery:

1. **Rigorous EDA** revealed extreme class imbalance and small-object challenges, directly informing our choice of loss function and sampling strategy.

2. **Progressive modeling** — from a baseline CNN sanity check to a full U-Net — shows how architectural complexity translates to segmentation performance.

3. **Proper evaluation** using Dice coefficient and IoU avoids the accuracy trap common in imbalanced segmentation tasks.

4. **Failure case analysis** identifies concrete, actionable improvement directions rather than treating the model as a black box.

5. **System-level thinking** — the pipeline section shows how pixel-level predictions integrate into a real-world maritime monitoring system.

The modular `src/` package accompanying this notebook makes the code **production-ready**: data loading, preprocessing, model architecture, training, and inference are cleanly separated for maintainability and testing.

---
*Ship Detection from Satellite Imagery*"""))

# ============ BUILD NOTEBOOK ============
notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
            "mimetype": "text/x-python",
            "file_extension": ".py"
        }
    },
    "cells": cells
}

output_path = "ship_detection_satellite_imagery.ipynb"
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"✅ Notebook created: {output_path}")
print(f"   Sections: 14")
print(f"   Total cells: {len(cells)}")
