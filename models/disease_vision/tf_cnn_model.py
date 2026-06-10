"""
PlantIQ AI Brain - TensorFlow CNN Model Architecture
EfficientNetB0-based plant disease classifier for 12 crop types (36 classes).

Architecture:
    Input (224x224x3)
    → Data Augmentation (training only)
    → EfficientNetB0 Backbone (ImageNet pretrained)
    → GlobalAveragePooling2D
    → BatchNorm → Dense(256, ReLU) → Dropout(0.4)
    → BatchNorm → Dense(128, ReLU) → Dropout(0.3)
    → Dense(num_classes, Softmax)
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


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
            layers.RandomBrightness(0.1),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )


def create_model(
    num_classes: int = 36,
    input_shape: tuple = (224, 224, 3),
) -> tuple:
    """
    Build the PlantIQ Disease Detection CNN.

    Args:
        num_classes: Number of disease classes (default: 36)
        input_shape: Input image dimensions (default: 224×224×3)

    Returns:
        (model, base_model) — the full Keras Model and the backbone sub-model
    """
    # ─── Input Layer ──────────────────────────────────────────────────
    inputs = keras.Input(shape=input_shape, name="input_image")

    # ─── Data Augmentation (active during training only) ──────────────
    x = create_data_augmentation()(inputs)

    # ─── EfficientNetB0 Preprocessing ─────────────────────────────────
    # Rescales pixel values from [0, 255] to the range expected by EfficientNet
    x = tf.keras.applications.efficientnet.preprocess_input(x)

    # ─── EfficientNetB0 Backbone ──────────────────────────────────────
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
        pooling=None,
    )

    # ─── Feature Extraction ───────────────────────────────────────────
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # ─── Classification Head ──────────────────────────────────────────
    x = layers.BatchNormalization(name="head_bn_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense_1")(x)
    x = layers.Dropout(0.4, name="head_dropout_1")(x)

    x = layers.BatchNormalization(name="head_bn_2")(x)
    x = layers.Dense(128, activation="relu", name="head_dense_2")(x)
    x = layers.Dropout(0.3, name="head_dropout_2")(x)

    # ─── Output ───────────────────────────────────────────────────────
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="PlantIQ_DiseaseNet")

    return model, base_model


def freeze_base(base_model) -> None:
    """Freeze all layers in the base model for Phase 1 (feature extraction)."""
    base_model.trainable = False
    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = sum(1 for layer in base_model.layers if not layer.trainable)
    print(f"[*] Base model FROZEN: {frozen} frozen, {trainable} trainable layers")


def unfreeze_top_layers(base_model, num_layers_to_unfreeze: int = 20) -> None:
    """
    Unfreeze the top N layers of the base model for Phase 2 (fine-tuning).

    Args:
        base_model: The EfficientNetB0 backbone
        num_layers_to_unfreeze: Number of top layers to make trainable
    """
    base_model.trainable = True

    # Freeze all layers except the top N
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False

    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = sum(1 for layer in base_model.layers if not layer.trainable)
    print(f"[*] Base model PARTIALLY UNFROZEN: {frozen} frozen, {trainable} trainable layers")


def get_model_summary(model) -> str:
    """Return a string representation of the model summary."""
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)
