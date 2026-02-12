"""
train.py — Training entry-point for ship detection models.

Usage
-----
    python src/train.py --model unet --epochs 30 --batch_size 16


"""

import argparse
import os

import numpy as np
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from data_loader import load_metadata, balanced_split, ShipDataGenerator
from model import build_baseline_cnn, build_transfer_model, build_unet


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_CSV = "../input/airbus-ship-detection/train_ship_segmentations_v2.csv"
DEFAULT_IMG_DIR = "../input/airbus-ship-detection/train_v2"
DEFAULT_WEIGHTS_DIR = "weights"


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args):
    """Run the full training pipeline."""

    # 1. Load & split
    print("[1/5] Loading metadata …")
    df = load_metadata(args.csv_path)

    print("[2/5] Creating balanced train/val split …")
    train_df, val_df = balanced_split(
        df, val_ratio=args.val_ratio, max_no_ship=args.max_no_ship
    )
    print(f"       Train: {len(train_df)} images | Val: {len(val_df)} images")

    # 2. Generators
    print("[3/5] Building data generators …")
    target_size = (args.img_size, args.img_size)

    train_gen = ShipDataGenerator(
        train_df,
        args.image_dir,
        batch_size=args.batch_size,
        target_size=target_size,
        augment=True,
    )
    val_gen = ShipDataGenerator(
        val_df,
        args.image_dir,
        batch_size=args.batch_size,
        target_size=target_size,
        augment=False,
    )

    # 3. Build model
    print(f"[4/5] Building model: {args.model} …")
    model_map = {
        "baseline": build_baseline_cnn,
        "transfer": build_transfer_model,
        "unet": build_unet,
    }
    model_fn = model_map.get(args.model)
    if model_fn is None:
        raise ValueError(
            f"Unknown model '{args.model}'. Choose from {list(model_map)}"
        )
    model = model_fn(input_shape=(*target_size, 3))
    model.summary()

    # 4. Callbacks
    os.makedirs(args.weights_dir, exist_ok=True)
    weight_path = os.path.join(
        args.weights_dir, f"{args.model}_best.weights.h5"
    )

    callbacks = [
        ModelCheckpoint(
            weight_path,
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_dice_coefficient",
            mode="max",
            patience=args.patience,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_dice_coefficient",
            mode="max",
            factor=0.5,
            patience=max(1, args.patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # 5. Train
    print("[5/5] Training …")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\n✅ Training complete. Best weights saved to: {weight_path}")
    return history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train a ship-detection segmentation model."
    )
    p.add_argument(
        "--model",
        type=str,
        default="unet",
        choices=["baseline", "transfer", "unet"],
        help="Model architecture to train.",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--max_no_ship", type=int, default=30000)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--csv_path", type=str, default=DEFAULT_CSV)
    p.add_argument("--image_dir", type=str, default=DEFAULT_IMG_DIR)
    p.add_argument("--weights_dir", type=str, default=DEFAULT_WEIGHTS_DIR)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
