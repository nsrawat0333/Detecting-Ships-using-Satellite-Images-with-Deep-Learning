"""
predict.py — Inference entry-point: load a trained model, run prediction on
a single satellite image, overlay the mask, and report the ship count.

Usage
-----
    python src/predict.py --image_path <path> --weights weights/unet_best.weights.h5


"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from skimage.io import imread
from skimage.morphology import label
from skimage.transform import resize

from model import build_unet, dice_coefficient, dice_loss, iou_metric


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def load_and_preprocess(image_path: str, target_size: tuple = (256, 256)):
    """Load an image from disk and resize for model input."""
    img = imread(image_path) / 255.0
    img_resized = resize(img, (*target_size, 3), preserve_range=True)
    return img, img_resized


def predict_mask(model, img_resized: np.ndarray, threshold: float = 0.5):
    """
    Run model inference and threshold the output.

    Returns
    -------
    mask : np.ndarray
        Binary mask at the model's output resolution.
    """
    pred = model.predict(img_resized[np.newaxis, ...])[0, ..., 0]
    return (pred > threshold).astype(np.uint8), pred


def count_ships(binary_mask: np.ndarray) -> int:
    """Count distinct connected components (i.e. detected ships)."""
    labelled = label(binary_mask)
    return labelled.max()


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def visualise_prediction(
    original_img: np.ndarray,
    raw_pred: np.ndarray,
    binary_mask: np.ndarray,
    ship_count: int,
):
    """
    Display a 3-panel figure: original image, raw probability map, and
    overlay of the thresholded mask.
    """
    # Resize mask back to original resolution for overlay
    mask_full = resize(
        binary_mask, original_img.shape[:2], preserve_range=True, order=0
    ).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original_img)
    axes[0].set_title("Satellite Image", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(raw_pred, cmap="hot")
    axes[1].set_title("Prediction Probability", fontsize=13, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(original_img)
    axes[2].imshow(mask_full, alpha=0.45, cmap="Reds")
    axes[2].set_title(
        f"Detected Ships: {ship_count}", fontsize=13, fontweight="bold"
    )
    axes[2].axis("off")

    plt.suptitle(
        "Ship Detection Pipeline — Inference Result",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(args):
    print(f"Loading model weights from: {args.weights}")
    model = build_unet(input_shape=(args.img_size, args.img_size, 3))
    model.load_weights(args.weights)

    print(f"Running inference on: {args.image_path}")
    original, resized = load_and_preprocess(
        args.image_path, target_size=(args.img_size, args.img_size)
    )

    binary_mask, raw_pred = predict_mask(
        model, resized, threshold=args.threshold
    )
    n_ships = count_ships(binary_mask)
    print(f"🚢 Detected ships: {n_ships}")

    visualise_prediction(original, raw_pred, binary_mask, n_ships)


def parse_args():
    p = argparse.ArgumentParser(description="Run ship detection inference.")
    p.add_argument("--image_path", type=str, required=True)
    p.add_argument(
        "--weights",
        type=str,
        default="weights/unet_best.weights.h5",
    )
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
