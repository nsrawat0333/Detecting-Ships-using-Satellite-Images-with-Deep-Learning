"""
model.py — Segmentation model architectures and custom metrics
for the Airbus Ship Detection project.

Provides three models of increasing complexity:
  1. Baseline CNN — minimal encoder–decoder
  2. Transfer-learning encoder — MobileNetV2 backbone
  3. U-Net — full encoder–decoder with skip connections


"""

import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K


# ===================================================================
# Custom Metrics & Losses
# ===================================================================

def dice_coefficient(y_true, y_pred, smooth: float = 1.0):
    """
    Dice coefficient (F1 for pixel-level segmentation).

    .. math::
        \\text{Dice} = \\frac{2 |A \\cap B|}{|A| + |B|}

    Parameters
    ----------
    y_true : tf.Tensor
    y_pred : tf.Tensor
    smooth : float
        Smoothing factor to avoid division by zero.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        K.sum(y_true_f) + K.sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    """Binary cross-entropy + (1 − Dice) combo loss."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + (1.0 - dice_coefficient(y_true, y_pred))


def iou_metric(y_true, y_pred, threshold: float = 0.5, smooth: float = 1.0):
    """
    Intersection-over-Union (Jaccard index).

    .. math::
        \\text{IoU} = \\frac{|A \\cap B|}{|A \\cup B|}
    """
    y_pred_bin = K.cast(y_pred > threshold, dtype="float32")
    intersection = K.sum(y_true * y_pred_bin)
    union = K.sum(y_true) + K.sum(y_pred_bin) - intersection
    return (intersection + smooth) / (union + smooth)


# ===================================================================
# 1. Baseline CNN
# ===================================================================

def build_baseline_cnn(
    input_shape: tuple = (256, 256, 3),
) -> Model:
    """
    Minimal encoder–decoder CNN for binary segmentation.

    Architecture: 3 × (Conv → BN → ReLU → MaxPool) → 3 × (UpSample → Conv).
    Intended as a *sanity-check* baseline before moving to U-Net.
    """
    inputs = layers.Input(shape=input_shape)

    # --- Encoder ---
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # --- Decoder ---
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)

    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)

    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(x)

    model = Model(inputs, x, name="BaselineCNN")
    model.compile(
        optimizer="adam", loss=dice_loss, metrics=[dice_coefficient, iou_metric]
    )
    return model


# ===================================================================
# 2. Transfer-Learning Encoder (MobileNetV2)
# ===================================================================

def build_transfer_model(
    input_shape: tuple = (256, 256, 3),
) -> Model:
    """
    Segmentation model with a MobileNetV2 encoder pre-trained on ImageNet.

    The encoder weights are frozen initially; call ``model.layers[1].trainable = True``
    and re-compile for fine-tuning.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base.trainable = False  # freeze encoder initially

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)

    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)

    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)

    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(x)

    model = Model(inputs, x, name="TransferMobileNetV2")
    model.compile(
        optimizer="adam", loss=dice_loss, metrics=[dice_coefficient, iou_metric]
    )
    return model


# ===================================================================
# 3. U-Net
# ===================================================================

def _conv_block(x, filters: int, name_prefix: str):
    """Two consecutive Conv → BN → ReLU blocks."""
    x = layers.Conv2D(
        filters, 3, padding="same", name=f"{name_prefix}_conv1"
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu1")(x)

    x = layers.Conv2D(
        filters, 3, padding="same", name=f"{name_prefix}_conv2"
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu2")(x)
    return x


def build_unet(
    input_shape: tuple = (256, 256, 3),
    start_filters: int = 32,
    depth: int = 4,
    dropout: float = 0.25,
) -> Model:
    """
    Standard U-Net architecture with configurable depth.

    Parameters
    ----------
    input_shape : tuple
    start_filters : int
        Number of filters in the first encoder block (doubles each level).
    depth : int
        Number of encoder/decoder levels.
    dropout : float
        Dropout rate applied after the bottleneck.

    Returns
    -------
    tensorflow.keras.Model
        Compiled U-Net model.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    skips = []

    # ---- Encoder path ----
    x = inputs
    for d in range(depth):
        filters = start_filters * (2 ** d)
        x = _conv_block(x, filters, name_prefix=f"enc{d}")
        skips.append(x)
        x = layers.MaxPooling2D(name=f"pool{d}")(x)

    # ---- Bottleneck ----
    bottleneck_filters = start_filters * (2 ** depth)
    x = _conv_block(x, bottleneck_filters, name_prefix="bottleneck")
    x = layers.Dropout(dropout, name="bottleneck_dropout")(x)

    # ---- Decoder path ----
    for d in reversed(range(depth)):
        filters = start_filters * (2 ** d)
        x = layers.UpSampling2D(name=f"up{d}")(x)
        x = layers.Concatenate(name=f"skip{d}")([x, skips[d]])
        x = _conv_block(x, filters, name_prefix=f"dec{d}")

    # ---- Output ----
    outputs = layers.Conv2D(
        1, 1, activation="sigmoid", name="output_mask"
    )(x)

    model = Model(inputs, outputs, name="UNet")
    model.compile(
        optimizer="adam", loss=dice_loss, metrics=[dice_coefficient, iou_metric]
    )
    return model
