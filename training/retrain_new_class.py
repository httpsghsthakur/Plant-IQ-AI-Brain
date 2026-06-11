import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime

# Setup workspace path
workspace_path = r"c:\Users\gt643\.gemini\antigravity\scratch\plantiq-ai-brain"
sys.path.insert(0, workspace_path)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def compute_class_weights(train_dir: Path, class_names: list) -> dict:
    class_counts = {}
    for idx, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        if class_dir.exists():
            count = len([f for f in class_dir.iterdir() if f.is_file()])
        else:
            count = 0
        class_counts[idx] = count

    total = sum(class_counts.values())
    n_classes = len(class_names)

    weights = {}
    for idx, count in class_counts.items():
        weights[idx] = total / (n_classes * count) if count > 0 else 1.0

    return weights

def retrain():
    print("=" * 70)
    print("  PlantIQ AI Brain - Model Surgery & Retraining")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    data_dir = os.path.join(workspace_path, "data", "tf_disease_dataset")
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    
    model_dir = Path(workspace_path) / "trained_models" / "disease_vision_tf"
    model_path = model_dir / "best_model.keras"
    mapping_path = model_dir / "class_mapping.json"
    
    # 1. Load class names in exact mapping order
    print(f"[*] Loading class mapping from {mapping_path}...")
    with open(mapping_path) as f:
        mapping = json.load(f)
    
    class_names = []
    for i in range(len(mapping)):
        val = mapping[str(i)]
        if isinstance(val, dict):
            class_names.append(val["class_name"])
        else:
            class_names.append(val)
            
    num_classes = len(class_names)
    print(f"[*] Total classes: {num_classes}")
    print(f"[*] Last class (newly added): {class_names[-1]}")
    
    # 2. Load Datasets
    print(f"[*] Loading datasets from {data_dir}...")
    batch_size = 32
    image_size = 224
    
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=42,
        class_names=class_names, # Enforce mapping indices
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
        class_names=class_names, # Enforce mapping indices
    )
    
    # Performance Optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    # Compute Class Weights
    class_weights = compute_class_weights(train_dir, class_names)
    print(f"[*] Class weight for new class ({class_names[-1]}): {class_weights[num_classes-1]:.3f}")
    
    # 3. Load model and perform surgery
    print(f"[*] Loading pre-trained model from {model_path}...")
    old_model = keras.models.load_model(str(model_path))
    
    print("[*] Extracting old prediction layer weights...")
    old_predictions_layer = old_model.get_layer("predictions")
    old_weights, old_biases = old_predictions_layer.get_weights()
    print(f"    Old weights shape: {old_weights.shape}")
    print(f"    Old biases shape: {old_biases.shape}")
    
    # Initialize new weights with shape (128, num_classes)
    feature_dim = old_weights.shape[0]
    new_weights = np.random.normal(scale=0.01, size=(feature_dim, num_classes))
    new_biases = np.zeros(shape=(num_classes,))
    
    # Copy weights for original classes (0 to num_classes - 2)
    new_weights[:, :num_classes-1] = old_weights
    new_biases[:num_classes-1] = old_biases
    
    # Construct the new model graph
    print("[*] Performing model surgery...")
    # Get output from the layer just before the predictions
    x = old_model.get_layer("head_dropout_2").output
    new_outputs = layers.Dense(num_classes, activation="softmax", name="predictions_new")(x)
    new_model = keras.Model(inputs=old_model.input, outputs=new_outputs, name="PlantIQ_DiseaseNet_Retrained")
    
    # Build the model by passing a dummy input so we can set weights
    print("[*] Initializing new model weights...")
    new_model(np.zeros((1, image_size, image_size, 3)))
    
    # Set the surgery weights into the new prediction layer
    new_model.get_layer("predictions_new").set_weights([new_weights, new_biases])
    print("    Surgery successful! Copied previous weights to new predictions layer.")
    
    # 4. Phase 1: Warmup Retraining (Freeze backbone & head, train only the new output layer)
    print("\n" + "=" * 70)
    print("  PHASE 1: Output Layer Warmup (Train new class mapping)")
    print("=" * 70)
    
    # Freeze everything except the new predictions layer
    for layer in new_model.layers:
        layer.trainable = False
    new_model.get_layer("predictions_new").trainable = True
    
    new_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    trainable_params = sum(int(tf.keras.backend.count_params(w)) for w in new_model.trainable_weights)
    print(f"[*] Trainable parameters (Phase 1): {trainable_params:,}")
    
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        str(model_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )
    
    start_time = time.time()
    new_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=2,
        class_weight=class_weights,
        callbacks=[checkpoint_callback],
        verbose=1,
    )
    print(f"[*] Phase 1 complete in {time.time() - start_time:.1f}s")
    
    # Load the best model from Phase 1 checkpoint
    print(f"[*] Loading best Phase 1 model...")
    new_model = keras.models.load_model(str(model_path))
    
    # 5. Phase 2: Fine-Tuning (Unfreeze top 20 layers of backbone, plus the custom head)
    print("\n" + "=" * 70)
    print("  PHASE 2: Fine-Tuning (Unfreeze Top 20 Backbone Layers + Custom Head)")
    print("=" * 70)
    
    # Let's find the base model (EfficientNetB0) in the new model
    base_model = None
    for layer in new_model.layers:
        if isinstance(layer, keras.Model) or "efficientnet" in layer.name.lower():
            base_model = layer
            break
            
    if base_model is None:
        print("[ERROR] Could not find EfficientNet backbone in the model graph!")
        sys.exit(1)
        
    base_model.trainable = True
    # Freeze all but top 20 layers of base model
    for layer in base_model.layers[:-20]:
        layer.trainable = False
        
    # Unfreeze the custom head layers
    head_layers = ["head_bn_1", "head_dense_1", "head_bn_2", "head_dense_2", "predictions_new"]
    for layer_name in head_layers:
        try:
            new_model.get_layer(layer_name).trainable = True
        except ValueError:
            pass
            
    new_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    trainable_params = sum(int(tf.keras.backend.count_params(w)) for w in new_model.trainable_weights)
    print(f"[*] Trainable parameters (Phase 2): {trainable_params:,}")
    
    start_time = time.time()
    new_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=2,
        class_weight=class_weights,
        callbacks=[checkpoint_callback],
        verbose=1,
    )
    print(f"[*] Phase 2 complete in {time.time() - start_time:.1f}s")
    
    # Save final model
    final_model_path = model_dir / "final_model.keras"
    # Load best validation model to save as final
    best_overall_model = keras.models.load_model(str(model_path))
    best_overall_model.save(str(final_model_path))
    print(f"[*] Final model successfully saved to: {final_model_path}")
    print("=" * 70)
    print("  RETRAINING SUCCESSFUL!")
    print("=" * 70)

if __name__ == "__main__":
    retrain()
