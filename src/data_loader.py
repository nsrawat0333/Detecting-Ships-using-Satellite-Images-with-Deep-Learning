"""
data_loader.py — Dataset loading, cleaning, and train/validation splitting
for the Airbus Ship Detection Challenge.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence
from skimage.io import imread
from preprocess import rle_decode, get_augmentation_pipeline


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def load_metadata(csv_path: str) -> pd.DataFrame:
    """
    Load and clean the segmentation CSV.

    Steps
    -----
    1. Read ``train_ship_segmentations_v2.csv``.
    2. Drop corrupted images (known bad IDs in the Kaggle dataset).
    3. Add binary ``has_ship`` column.
    4. Aggregate per-image: count ships per image and merge all RLE strings.

    Parameters
    ----------
    csv_path : str
        Absolute path to the segmentation CSV.

    Returns
    -------
    pd.DataFrame
        Cleaned, per-image metadata with columns:
        ``ImageId``, ``EncodedPixels``, ``has_ship``, ``ship_count``.
    """
    masks = pd.read_csv(csv_path)
    masks["has_ship"] = masks["EncodedPixels"].notna().astype(int)

    # Corrupted images known from Kaggle discussions
    EXCLUDE_LIST = ["6384c3e78.jpg"]
    masks = masks[~masks["ImageId"].isin(EXCLUDE_LIST)]

    # Aggregate: one row per image
    ship_counts = (
        masks.groupby("ImageId")["has_ship"]
        .sum()
        .reset_index()
        .rename(columns={"has_ship": "ship_count"})
    )

    # Keep RLE strings grouped per image (list of strings)
    rle_groups = (
        masks.groupby("ImageId")["EncodedPixels"]
        .apply(list)
        .reset_index()
    )

    df = ship_counts.merge(rle_groups, on="ImageId")
    df["has_ship"] = (df["ship_count"] > 0).astype(int)
    return df


def balanced_split(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    max_no_ship: int = 30_000,
    random_state: int = 42,
) -> tuple:
    """
    Create a balanced train/validation split.

    The Airbus dataset is heavily skewed (~78 % images have **no** ship).
    This function under-samples the no-ship class to ``max_no_ship`` images,
    then performs a stratified split.

    Parameters
    ----------
    df : pd.DataFrame
        Per-image metadata (output of :func:`load_metadata`).
    val_ratio : float
        Fraction of data reserved for validation.
    max_no_ship : int
        Maximum number of no-ship images to retain.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    (train_df, val_df) : tuple of pd.DataFrame
    """
    ship_imgs = df[df["has_ship"] == 1]
    no_ship_imgs = df[df["has_ship"] == 0]

    if len(no_ship_imgs) > max_no_ship:
        no_ship_imgs = no_ship_imgs.sample(
            n=max_no_ship, random_state=random_state
        )

    balanced = pd.concat([ship_imgs, no_ship_imgs]).reset_index(drop=True)

    train_df, val_df = train_test_split(
        balanced,
        test_size=val_ratio,
        stratify=balanced["has_ship"],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Keras-compatible data generator
# ---------------------------------------------------------------------------

class ShipDataGenerator(Sequence):
    """
    Keras ``Sequence``-based generator that yields ``(image, mask)`` batches.

    Features
    --------
    * Decodes RLE masks on the fly (no need to materialise 192 k masks).
    * Optional Albumentations augmentation pipeline.
    * Resizes to ``target_size`` for GPU-friendly training.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        batch_size: int = 16,
        target_size: tuple = (256, 256),
        augment: bool = False,
        img_shape: tuple = (768, 768),
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.target_size = target_size
        self.img_shape = img_shape
        self.augment = augment
        self.aug_pipeline = get_augmentation_pipeline() if augment else None

    def __len__(self):
        return int(np.ceil(len(self.df) / self.batch_size))

    def __getitem__(self, idx):
        batch = self.df.iloc[
            idx * self.batch_size : (idx + 1) * self.batch_size
        ]
        images, masks = [], []

        for _, row in batch.iterrows():
            img = imread(
                os.path.join(self.image_dir, row["ImageId"])
            ) / 255.0

            # Build combined mask from all RLE strings for this image
            mask = np.zeros(self.img_shape[:2], dtype=np.uint8)
            for rle in row["EncodedPixels"]:
                if isinstance(rle, str):
                    mask += rle_decode(rle, shape=self.img_shape[:2])
            mask = np.clip(mask, 0, 1)

            # Augmentation
            if self.augment and self.aug_pipeline:
                augmented = self.aug_pipeline(image=img, mask=mask)
                img, mask = augmented["image"], augmented["mask"]

            # Resize
            from skimage.transform import resize
            img = resize(img, (*self.target_size, 3), preserve_range=True)
            mask = resize(
                mask, self.target_size, preserve_range=True, order=0
            )

            images.append(img)
            masks.append(mask[..., np.newaxis])  # (H, W, 1)

        return np.array(images, dtype=np.float32), np.array(
            masks, dtype=np.float32
        )

    def on_epoch_end(self):
        self.df = self.df.sample(frac=1).reset_index(drop=True)
