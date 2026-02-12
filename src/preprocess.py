"""
preprocess.py — RLE encoding/decoding, mask utilities, and augmentation
pipeline for the Airbus Ship Detection project.
"""

import numpy as np
import albumentations as A


# ---------------------------------------------------------------------------
# Run-Length Encoding / Decoding
# ---------------------------------------------------------------------------

def rle_decode(rle_string: str, shape: tuple = (768, 768)) -> np.ndarray:
    """
    Decode a run-length-encoded string into a binary mask.

    The Airbus dataset stores masks as RLE strings where each pair of numbers
    represents (start_pixel, run_length) in **column-major** (Fortran) order.

    Parameters
    ----------
    rle_string : str
        Space-separated RLE string, e.g. ``"1 3 10 5"``.
    shape : tuple of int
        (height, width) of the output mask.

    Returns
    -------
    np.ndarray
        Binary mask of shape ``(height, width)`` with dtype ``uint8``.
    """
    if not isinstance(rle_string, str) or rle_string.strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    s = list(map(int, rle_string.split()))
    starts, lengths = s[0::2], s[1::2]

    # 1-indexed → 0-indexed
    starts = [x - 1 for x in starts]

    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start : start + length] = 1

    # Column-major reshape then transpose → row-major mask
    return flat.reshape(shape[1], shape[0]).T


def rle_encode(mask: np.ndarray) -> str:
    """
    Encode a binary mask into a run-length-encoded string.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask of shape ``(height, width)``.

    Returns
    -------
    str
        RLE-encoded string (1-indexed, column-major order).
    """
    # Transpose → column-major flat
    flat = mask.T.flatten()
    flat = np.concatenate([[0], flat, [0]])
    runs = np.where(flat[1:] != flat[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def masks_as_image(rle_list: list, shape: tuple = (768, 768)) -> np.ndarray:
    """
    Combine a list of RLE strings into a single binary mask.

    Parameters
    ----------
    rle_list : list of str
        Each element is an RLE string for one ship instance.
    shape : tuple of int
        (height, width) of the output mask.

    Returns
    -------
    np.ndarray
        Combined binary mask, clipped to [0, 1].
    """
    combined = np.zeros(shape, dtype=np.uint8)
    for rle in rle_list:
        if isinstance(rle, str):
            combined += rle_decode(rle, shape=shape)
    return np.clip(combined, 0, 1)


# ---------------------------------------------------------------------------
# Augmentation pipeline
# ---------------------------------------------------------------------------

def get_augmentation_pipeline() -> A.Compose:
    """
    Return an Albumentations augmentation pipeline suitable for satellite
    imagery segmentation.

    Augmentations are kept *physically plausible* for overhead imagery:
    flips, 90° rotations, brightness/contrast shifts, and slight blur.

    Returns
    -------
    albumentations.Compose
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.15, contrast_limit=0.15, p=0.3
        ),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.HueSaturationValue(
            hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.2
        ),
    ])
