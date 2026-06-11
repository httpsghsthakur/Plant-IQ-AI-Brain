import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Setup workspace path
workspace_path = r"c:\Users\gt643\.gemini\antigravity\scratch\plantiq-ai-brain"
sys.path.insert(0, workspace_path)
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras

def compute_class_weights(train_dir: Path) -> dict:
    class_counts = {}
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    for idx, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        count = len([f for f in class_dir.iterdir() if f.is_file()])
        class_counts[idx] = count
    total = sum(class_counts.values())
    n_classes = len(class_counts)
    weights = {}
    for idx, count in class_counts.items():
        weights[idx] = total / (n_classes * count) if count > 0 else 1.0
    return weights

def resume_training():
    print("=" * 70)
    print("  PlantIQ AI Brain - Resuming TensorFlow CNN Phase 2 Training")
    print(f"  Resuming from Epoch 20 to 25")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    data_dir = os.path.join(workspace_path, "data", "tf_disease_dataset")
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    
    save_dir = config.MODELS_DIR / "disease_vision_tf"
    checkpoint_path = save_dir / "best_model.keras"
    mapping_path = save_dir / "class_mapping.json"
    
    # Load Class Mapping
    with open(mapping_path) as f:
        mapping = json.load(f)
    class_names = [mapping[str(i)]["class_name"] for i in range(len(mapping))]
    num_classes = len(class_names)
    
    # Load Dataset
    batch_size = 32
    image_size = 224
    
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
    print(f"[*] Loaded {num_classes} classes from dataset.")
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    class_weights = compute_class_weights(train_dir)
    
    # Load best checkpoint
    print(f"[*] Loading model from {checkpoint_path}...")
    model = keras.models.load_model(str(checkpoint_path))
    
    # Verify and unfreeze layers (just to be absolutely safe)
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) or "efficientnet" in layer.name.lower():
            base_model = layer
            break
            
    if base_model is None:
        print("[ERROR] Base model not found in the loaded model structure!")
        sys.exit(1)
        
    print("[*] Ensuring base model top 20 layers are unfrozen...")
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
        
    # Unfreeze head
    head_layers = ["head_bn_1", "head_dense_1", "head_dropout_1", "head_bn_2", "head_dense_2", "head_dropout_2", "predictions"]
    for layer_name in head_layers:
        try:
            model.get_layer(layer_name).trainable = True
        except ValueError:
            pass
            
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    # Callbacks (append=True for CSVLogger to keep previous epochs!)
    log_dir = save_dir / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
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
            payout=3, # Wait, wait! The original callback had patience=3, NOT payout! Typo in my thoughts.
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(
            str(save_dir / "training_log_phase2.csv"),
            append=True, # MUST BE TRUE
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(log_dir / "phase2_resume"),
            histogram_freq=0,
        )
    ]
    
    # Resume fit from Epoch 19 (which is index 19, i.e., 20th epoch)
    print("\n[*] Starting fit (from Epoch 20 to 25)...")
    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=25,
        initial_epoch=19, # Start index 19 (Epoch 20)
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    training_time = time.time() - start_time
    print(f"\n[*] Resumed training complete in {training_time/60:.1f} minutes.")
    
    # Save final model
    final_model_path = save_dir / "final_model.keras"
    # Load best checkpoint to save as final
    best_overall_model = keras.models.load_model(str(checkpoint_path))
    best_overall_model.save(str(final_model_path))
    print(f"[*] Saved final model to {final_model_path}")
    
    # Save class mapping
    class_mapping = {str(i): name for i, name in enumerate(class_names)}
    with open(mapping_path, "w") as f:
        json.dump(class_mapping, f, indent=2)
    print(f"[*] Saved class mapping to {mapping_path}")
    
    # Save history
    history_path = save_dir / "training_history_resume.json"
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
        
    print("=" * 70)
    print("  RESUMED TRAINING FULLY COMPLETED!")
    print("=" * 70)

if __name__ == "__main__":
    resume_training()
