"""
PlantIQ AI Brain - TensorFlow CNN Model Architecture
From-scratch multi-backbone plant disease classifier (4M to 28M+ parameters).

Supported open-source backbones (all initialized from random weights, weights=None):
    - EfficientNetB0  (~4.4M params, fast edge baseline)
    - EfficientNetB2  (~8.5M params, balanced accuracy/speed)
    - EfficientNetV2S (~21.5M params, default high-accuracy backbone)
    - ConvNeXtTiny    (~28.8M params, high-capacity modern ConvNet)
    - ResNet50V2      (~24.2M params, classic deep residual backbone)
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SUPPORTED_BACKBONES = {
    "EfficientNetB0": (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input),
    "EfficientNetB2": (tf.keras.applications.EfficientNetB2, tf.keras.applications.efficientnet.preprocess_input),
    "EfficientNetV2S": (tf.keras.applications.EfficientNetV2S, tf.keras.applications.efficientnet_v2.preprocess_input),
    "EfficientNetV2M": (tf.keras.applications.EfficientNetV2M, tf.keras.applications.efficientnet_v2.preprocess_input),
    "ConvNeXtTiny": (tf.keras.applications.ConvNeXtTiny, tf.keras.applications.convnext.preprocess_input),
    "ConvNeXtSmall": (tf.keras.applications.ConvNeXtSmall, tf.keras.applications.convnext.preprocess_input),
    "ResNet50V2": (tf.keras.applications.ResNet50V2, tf.keras.applications.resnet_v2.preprocess_input),
}


def create_data_augmentation() -> keras.Sequential:
    """
    Build the data augmentation pipeline.
    Applied only during training (layers are no-ops during inference).
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )


def create_model(
    num_classes: int = 36,
    input_shape: tuple = (224, 224, 3),
    backbone: str = "EfficientNetV2S",
) -> tuple:
    """
    Build the PlantIQ Disease Detection CNN from random initialization.

    Args:
        num_classes: Number of disease classes (default: 36)
        input_shape: Input image dimensions (default: 224x224x3)
        backbone: Architecture name from SUPPORTED_BACKBONES

    Returns:
        (model, base_model) — the full Keras Model and the backbone sub-model
    """
    if backbone not in SUPPORTED_BACKBONES:
        supported = ", ".join(sorted(SUPPORTED_BACKBONES))
        raise ValueError(f"Unsupported backbone '{backbone}'. Choose from: {supported}")

    backbone_cls, preprocess_fn = SUPPORTED_BACKBONES[backbone]

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = create_data_augmentation()(inputs)
    x = preprocess_fn(x)

    # Random initialization only — never download third-party pretrained weights
    base_model = backbone_cls(
        include_top=False,
        weights=None,
        input_tensor=x,
        pooling=None,
    )

    # Dual pooling captures both global leaf texture and localized lesion hotspots
    feat = base_model.output
    avg_pool = layers.GlobalAveragePooling2D(name="global_avg_pool")(feat)
    max_pool = layers.GlobalMaxPooling2D(name="global_max_pool")(feat)
    pooled = layers.Concatenate(name="dual_pool")([avg_pool, max_pool])

    # High-capacity classification head
    head = layers.BatchNormalization(name="head_bn_1")(pooled)
    head = layers.Dense(512, activation="swish", name="head_dense_1")(head)
    head = layers.Dropout(0.35, name="head_dropout_1")(head)

    head = layers.BatchNormalization(name="head_bn_2")(head)
    head = layers.Dense(256, activation="swish", name="head_dense_2")(head)
    head = layers.Dropout(0.25, name="head_dropout_2")(head)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(head)
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"PlantIQ_{backbone}")
    return model, base_model


def freeze_base(base_model) -> None:
    """Freeze all layers in the base model for Phase 1 (head warmup)."""
    base_model.trainable = False
    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = sum(1 for layer in base_model.layers if not layer.trainable)
    print(f"[*] Base model FROZEN: {frozen} frozen, {trainable} trainable layers")


def unfreeze_top_layers(base_model, num_layers_to_unfreeze: int = 40) -> None:
    """Unfreeze the top N layers of the base model for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = sum(1 for layer in base_model.layers if not layer.trainable)
    print(f"[*] Base model PARTIALLY UNFROZEN: {frozen} frozen, {trainable} trainable layers")
