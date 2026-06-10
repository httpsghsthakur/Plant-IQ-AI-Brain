"""
PlantIQ AI Brain - TensorFlow CNN Training Pipeline
Two-phase training: Feature Extraction (frozen backbone) → Fine-Tuning (top layers)

Usage:
    python training/train_tf_cnn.py
    python training/train_tf_cnn.py --epochs1 10 --epochs2 25 --batch_size 32
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# Suppress TF verbose logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras


def compute_class_weights(train_dir: Path) -> dict:
    """Compute balanced class weights from the training directory structure."""
    class_counts = {}
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    for idx, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        count = len([f for f in class_dir.iterdir() if f.is_file()])
        class_counts[idx] = count

    total = sum(class_counts.values())
    n_classes = len(class_counts)

    # sklearn-style balanced weights: total / (n_classes × count_per_class)
    weights = {}
    for idx, count in class_counts.items():
        weights[idx] = total / (n_classes * count) if count > 0 else 1.0

    return weights


def train(
    data_dir: str = None,
    epochs_phase1: int = 10,
    epochs_phase2: int = 25,
    batch_size: int = 32,
    image_size: int = 224,
    lr_phase1: float = 1e-3,
    lr_phase2: float = 1e-5,
    max_train_samples: int = None,
):
    """
    Two-phase training pipeline for plant disease detection CNN.

    Phase 1 — Feature Extraction:
        Freeze EfficientNetB0 backbone, train only the custom head.
        High learning rate (1e-3), Adam optimizer.

    Phase 2 — Fine-Tuning:
        Unfreeze top 20 layers of backbone.
        Very low learning rate (1e-5) to preserve pretrained features.
    """
    print("=" * 70)
    print("  PlantIQ AI Brain - TensorFlow CNN Training Pipeline")
    print("  Architecture: EfficientNetB0 + Custom Classification Head")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ─── Setup Paths ──────────────────────────────────────────────────
    if data_dir is None:
        data_dir = str(Path(__file__).parent.parent / "data" / "tf_disease_dataset")

    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"

    save_dir = config.MODELS_DIR / "disease_vision_tf"
    save_dir.mkdir(parents=True, exist_ok=True)

    log_dir = save_dir / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)

    if not train_dir.exists() or not val_dir.exists():
        print(f"\n[ERROR] Dataset not found at {data_dir}")
        print("Run 'python training/prepare_tf_dataset.py' first.")
        sys.exit(1)

    # ─── Check GPU Availability ───────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"\n[GPU] Found {len(gpus)} GPU(s): {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\n[CPU] No GPU detected. Training on CPU (this will be slower).")

    # ─── Load Datasets ────────────────────────────────────────────────
    print(f"\n[*] Loading dataset from: {data_dir}")

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=42,
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    # Count images
    train_count = 0
    for c in class_names:
        cdir = train_dir / c
        if cdir.exists():
            train_count += len([f for f in cdir.iterdir() if f.is_file()])

    val_count = 0
    for c in class_names:
        cdir = val_dir / c
        if cdir.exists():
            val_count += len([f for f in cdir.iterdir() if f.is_file()])

    print(f"[*] Classes:           {num_classes}")
    print(f"[*] Training images:   {train_count:,}")
    print(f"[*] Validation images: {val_count:,}")
    print(f"[*] Batch size:        {batch_size}")
    print(f"[*] Image size:        {image_size}x{image_size}")

    # ─── Performance Optimization ─────────────────────────────────────
    if max_train_samples is not None:
        max_batches = int(np.ceil(max_train_samples / batch_size))
        train_ds = train_ds.take(max_batches)
        print(f"[*] Limiting training dataset to {max_batches} batches (~{max_batches * batch_size} images)")
        train_count = min(train_count, max_batches * batch_size)

    AUTOTUNE = tf.data.AUTOTUNE
    # We remove .cache() to prevent Out-Of-Memory (OOM) crashes on large datasets (23GB in RAM),
    # while .prefetch() still ensures asynchronous batch loading.
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    # ─── Compute Class Weights ────────────────────────────────────────
    print("\n[*] Computing class weights for imbalanced data...")
    class_weights = compute_class_weights(train_dir)

    min_w = min(class_weights.values())
    max_w = max(class_weights.values())
    print(f"[*] Class weight range: [{min_w:.3f}, {max_w:.3f}]")

    # ─── Build Model ──────────────────────────────────────────────────
    print("\n[*] Building EfficientNetB0 model...")

    from models.disease_vision.tf_cnn_model import create_model, freeze_base, unfreeze_top_layers

    model, base_model = create_model(
        num_classes=num_classes,
        input_shape=(image_size, image_size, 3),
    )

    total_params = model.count_params()
    print(f"[*] Total parameters: {total_params:,}")

    # ─── Define Callbacks ─────────────────────────────────────────────
    checkpoint_path = save_dir / "best_model.keras"

    callbacks_phase1 = [
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir / "phase1"),
            histogram_freq=0,
        ),
        keras.callbacks.CSVLogger(
            str(save_dir / "training_log_phase1.csv"),
            append=False,
        ),
    ]

    callbacks_phase2 = [
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir / "phase2"),
            histogram_freq=0,
        ),
        keras.callbacks.CSVLogger(
            str(save_dir / "training_log_phase2.csv"),
            append=False,
        ),
    ]

    # ═══════════════════════════════════════════════════════════════════
    #  PHASE 1: FEATURE EXTRACTION (Frozen Backbone)
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PHASE 1: Feature Extraction (Frozen Backbone)")
    print(f"  Epochs: {epochs_phase1} | LR: {lr_phase1} | Optimizer: Adam")
    print("=" * 70)

    freeze_base(base_model)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_phase1),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    trainable_params = sum(
        int(tf.keras.backend.count_params(w)) for w in model.trainable_weights
    )
    print(f"[*] Trainable parameters (Phase 1): {trainable_params:,}")

    start_phase1 = time.time()
    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase1,
        class_weight=class_weights,
        callbacks=callbacks_phase1,
        verbose=1,
    )
    phase1_time = time.time() - start_phase1

    phase1_best_acc = max(history_phase1.history["val_accuracy"])
    print(f"\n[PHASE 1 COMPLETE] Best val accuracy: {phase1_best_acc:.4f} ({phase1_time:.1f}s)")

    # ═══════════════════════════════════════════════════════════════════
    #  PHASE 2: FINE-TUNING (Unfreeze Top Layers)
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PHASE 2: Fine-Tuning (Unfreeze Top 20 Layers)")
    print(f"  Epochs: {epochs_phase2} | LR: {lr_phase2} | Optimizer: Adam")
    print("=" * 70)

    unfreeze_top_layers(base_model, num_layers_to_unfreeze=20)

    # Recompile with much lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_phase2),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    trainable_params = sum(
        int(tf.keras.backend.count_params(w)) for w in model.trainable_weights
    )
    print(f"[*] Trainable parameters (Phase 2): {trainable_params:,}")

    start_phase2 = time.time()
    history_phase2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase2,
        class_weight=class_weights,
        callbacks=callbacks_phase2,
        verbose=1,
    )
    phase2_time = time.time() - start_phase2

    phase2_best_acc = max(history_phase2.history["val_accuracy"])
    print(f"\n[PHASE 2 COMPLETE] Best val accuracy: {phase2_best_acc:.4f} ({phase2_time:.1f}s)")

    # ═══════════════════════════════════════════════════════════════════
    #  SAVE FINAL ARTIFACTS
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  Saving Final Artifacts")
    print("=" * 70)

    # Save final model
    final_model_path = save_dir / "final_model.keras"
    model.save(str(final_model_path))
    print(f"[*] Final model saved: {final_model_path}")

    # Save class mapping
    class_mapping = {str(i): name for i, name in enumerate(class_names)}
    mapping_path = save_dir / "class_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(class_mapping, f, indent=2)
    print(f"[*] Class mapping saved: {mapping_path}")

    # Save combined training history
    combined_history = {
        "phase1": {k: [float(v) for v in vals] for k, vals in history_phase1.history.items()},
        "phase2": {k: [float(v) for v in vals] for k, vals in history_phase2.history.items()},
    }
    history_path = save_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(combined_history, f, indent=2)
    print(f"[*] Training history saved: {history_path}")

    # Save training config / metadata
    best_overall = max(phase1_best_acc, phase2_best_acc)
    training_config = {
        "architecture": "EfficientNetB0",
        "framework": "TensorFlow/Keras",
        "tf_version": tf.__version__,
        "num_classes": num_classes,
        "image_size": image_size,
        "batch_size": batch_size,
        "phase1_epochs": epochs_phase1,
        "phase2_epochs": epochs_phase2,
        "phase1_lr": lr_phase1,
        "phase2_lr": lr_phase2,
        "phase1_best_val_accuracy": round(float(phase1_best_acc), 4),
        "phase2_best_val_accuracy": round(float(phase2_best_acc), 4),
        "best_val_accuracy": round(float(best_overall), 4),
        "phase1_training_time_seconds": round(phase1_time, 1),
        "phase2_training_time_seconds": round(phase2_time, 1),
        "total_training_time_seconds": round(phase1_time + phase2_time, 1),
        "train_images": train_count,
        "val_images": val_count,
        "class_names": class_names,
        "gpu_available": len(gpus) > 0,
        "timestamp": datetime.now().isoformat(),
    }
    config_path = save_dir / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(training_config, f, indent=2)
    print(f"[*] Training config saved: {config_path}")

    # ─── Final Summary ────────────────────────────────────────────────
    total_time = phase1_time + phase2_time
    target_met = best_overall >= 0.92

    print(f"\n{'=' * 70}")
    print(f"  TRAINING COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Best Validation Accuracy: {best_overall:.4f} ({best_overall * 100:.2f}%)")
    print(f"  Phase 1 Best: {phase1_best_acc:.4f}")
    print(f"  Phase 2 Best: {phase2_best_acc:.4f}")
    print(f"  Total Time:   {total_time / 60:.1f} minutes")
    print(f"  Model saved:  {save_dir}")

    if target_met:
        print(f"\n  [OK] TARGET MET: {best_overall * 100:.2f}% >= 92%")
    else:
        print(f"\n  [!!] TARGET NOT MET: {best_overall * 100:.2f}% < 92%")
        print(f"  Consider: increasing epochs, adjusting LR, or adding more augmentation")

    print(f"{'=' * 70}")

    return {
        "best_accuracy": float(best_overall),
        "phase1_accuracy": float(phase1_best_acc),
        "phase2_accuracy": float(phase2_best_acc),
        "total_time_seconds": round(total_time, 1),
        "num_classes": num_classes,
        "target_met": target_met,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PlantIQ TensorFlow CNN Trainer")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to tf_disease_dataset")
    parser.add_argument("--epochs1", type=int, default=10, help="Phase 1 epochs (feature extraction)")
    parser.add_argument("--epochs2", type=int, default=25, help="Phase 2 epochs (fine-tuning)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--image_size", type=int, default=224, help="Image size (square)")
    parser.add_argument("--lr1", type=float, default=1e-3, help="Phase 1 learning rate")
    parser.add_argument("--lr2", type=float, default=1e-5, help="Phase 2 learning rate")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of training samples")
    args = parser.parse_args()

    results = train(
        data_dir=args.data_dir,
        epochs_phase1=args.epochs1,
        epochs_phase2=args.epochs2,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr_phase1=args.lr1,
        lr_phase2=args.lr2,
        max_train_samples=args.max_samples,
    )
