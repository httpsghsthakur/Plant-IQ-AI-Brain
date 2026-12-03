"""Train PlantIQ's image classifier from random weights using local image files."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.disease_vision.local_artifact import LABELS_FILE, MODEL_FILE, write_provenance


def _compute_class_weights(dataset, num_classes: int) -> dict[int, float]:
    """Compute balanced inverse-frequency class weights from a batched integer-label dataset."""
    counts = Counter()
    for _, labels in dataset:
        for label in labels.numpy().tolist():
            counts[int(label)] += 1
    total = sum(counts.values())
    if total == 0:
        return {i: 1.0 for i in range(num_classes)}
    return {
        i: float(total / (num_classes * max(1, counts.get(i, 1))))
        for i in range(num_classes)
    }


def train(
    data_dir: str | None = None,
    epochs_phase1: int = 10,
    epochs_phase2: int = 30,
    batch_size: int = 32,
    image_size: int = 224,
    lr_phase1: float = 1e-3,
    lr_phase2: float = 3e-4,
    max_train_samples: int | None = None,
    output_dir: str | None = None,
    backbone: str = "EfficientNetV2S",
    label_smoothing: float = 0.05,
):
    if not data_dir:
        raise ValueError("Provide a local dataset directory with --data_dir")
    if epochs_phase1 < 1 or epochs_phase2 < 0 or batch_size < 1 or image_size < 32:
        raise ValueError("Use positive initial epochs and batch size, non-negative second epochs, and image size of at least 32")
    if max_train_samples is not None and max_train_samples < 1:
        raise ValueError("max_samples must be positive")

    train_dir, val_dir = Path(data_dir) / "train", Path(data_dir) / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise ValueError("Dataset requires train and val directories")
    class_names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    validation_classes = sorted(path.name for path in val_dir.iterdir() if path.is_dir())
    if class_names != validation_classes or len(class_names) < 2 or any(
        not all(name.partition("___")[::2]) for name in class_names
    ):
        raise ValueError("Train and validation data require matching crop___condition directories for at least two classes")

    import tensorflow as tf
    from tensorflow import keras
    from models.disease_vision.tf_cnn_model import create_model

    keras.utils.set_random_seed(42)
    dataset_options = {
        "class_names": class_names,
        "image_size": (image_size, image_size),
        "batch_size": batch_size,
        "label_mode": "int",
    }
    training = keras.utils.image_dataset_from_directory(train_dir, shuffle=True, seed=42, **dataset_options)
    validation = keras.utils.image_dataset_from_directory(val_dir, shuffle=False, **dataset_options)
    if max_train_samples is not None:
        training = training.unbatch().take(max_train_samples).batch(batch_size)

    num_classes = len(class_names)
    class_weights = _compute_class_weights(training, num_classes)

    # Convert to one-hot to support label smoothing for better generalization & calibration
    def to_one_hot(images, labels):
        return images, tf.one_hot(labels, depth=num_classes)

    autotune = tf.data.AUTOTUNE
    training_ds = training.map(to_one_hot, num_parallel_calls=autotune).prefetch(autotune)
    validation_ds = validation.map(to_one_hot, num_parallel_calls=autotune).prefetch(autotune)

    model, _ = create_model(
        num_classes=num_classes,
        input_shape=(image_size, image_size, 3),
        backbone=backbone,
    )
    total_params = int(model.count_params())
    print(f"[*] Initialized {backbone} from scratch ({total_params:,} parameters) for {num_classes} classes")

    bundle = Path(output_dir) if output_dir else (
        Path("training_output") / datetime.now(timezone.utc).strftime("disease_vision_%Y%m%dT%H%M%S%fZ")
    )
    bundle.mkdir(parents=True, exist_ok=False)

    checkpoint = keras.callbacks.ModelCheckpoint(
        str(bundle / MODEL_FILE),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=7,
        restore_best_weights=True,
        mode="max",
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    history = {}
    for name, epochs, learning_rate in (
        ("phase1", epochs_phase1, lr_phase1),
        ("phase2", epochs_phase2, lr_phase2),
    ):
        if epochs:
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
                loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
                metrics=["accuracy"],
            )
            history[name] = model.fit(
                training_ds,
                validation_data=validation_ds,
                epochs=epochs,
                class_weight=class_weights,
                callbacks=[checkpoint, early_stop, reduce_lr],
            ).history

    labels = {str(index): name for index, name in enumerate(class_names)}
    (bundle / LABELS_FILE).write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (bundle / "training_history.json").write_text(
        json.dumps(
            {
                "backbone": backbone,
                "total_params": total_params,
                "image_size": image_size,
                "label_smoothing": label_smoothing,
                "history": history,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    write_provenance(bundle)
    print(f"Saved local training bundle to {bundle.resolve()}")
    return {
        "bundle": str(bundle),
        "backbone": backbone,
        "total_params": total_params,
        "num_classes": len(labels),
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True, help="Local directory containing train and val images")
    parser.add_argument("--output_dir", help="New directory for the training bundle")
    parser.add_argument("--backbone", default="EfficientNetV2S", help="EfficientNetV2S, ConvNeXtTiny, EfficientNetB2, EfficientNetB0, ResNet50V2")
    parser.add_argument("--epochs1", type=int, default=10)
    parser.add_argument("--epochs2", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--lr1", type=float, default=1e-3)
    parser.add_argument("--lr2", type=float, default=3e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--max_samples", type=int)
    args = parser.parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs_phase1=args.epochs1,
        epochs_phase2=args.epochs2,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr_phase1=args.lr1,
        lr_phase2=args.lr2,
        max_train_samples=args.max_samples,
        backbone=args.backbone,
        label_smoothing=args.label_smoothing,
    )
