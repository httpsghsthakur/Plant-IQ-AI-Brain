"""
PlantIQ AI Brain - TensorFlow Inference Service
Production-ready inference for the trained EfficientNetB0 disease classifier.
Mirrors the PyTorch DiseaseVisionService interface for seamless integration.
"""
import io
import os
import json
import hashlib
from pathlib import Path

import config

import numpy as np

try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    from tensorflow import keras

    TF_AVAILABLE = True
except ImportError as e:
    print(f"[WARN] TensorFlow not available: {e}")
    TF_AVAILABLE = False

from PIL import Image

# ─── Treatment Recommendations (all 36 classes) ─────────────────────────
DISEASE_TREATMENTS = {
    # Apple
    "Apple___Apple_scab": "Apply fungicides (captan or myclobutanil) at bud break. Remove fallen infected leaves. Prune for air circulation.",
    "Apple___Black_rot": "Remove infected fruit and cankers. Apply fungicide sprays. Maintain tree vigor through proper nutrition.",
    "Apple___Cedar_apple_rust": "Apply fungicide at pink bud stage. Remove nearby juniper/cedar hosts within 2 miles if possible.",
    "Apple___healthy": "No treatment required. Maintain regular monitoring, proper nutrition, and irrigation schedule.",
    # Cherry
    "Cherry_including_sour___Powdery_mildew": "Apply sulfur-based fungicides. Improve air circulation by pruning. Avoid overhead irrigation.",
    "Cherry_including_sour___healthy": "No treatment required. Continue monitoring and maintain good orchard practices.",
    # Corn
    "Corn_maize___Cercospora_leaf_spot_Gray_leaf_spot": "Apply foliar fungicides (strobilurin). Use resistant hybrids. Rotate crops annually.",
    "Corn_maize___Common_rust_": "Apply fungicides if severe. Plant resistant varieties. Monitor humidity levels.",
    "Corn_maize___Northern_Leaf_Blight": "Use resistant hybrids. Apply foliar fungicides. Practice crop rotation.",
    "Corn_maize___healthy": "No treatment required. Maintain proper fertilization and irrigation.",
    # Grape
    "Grape___Black_rot": "Apply fungicide (myclobutanil) from bud break. Remove mummified fruit. Ensure good canopy management.",
    "Grape___Esca_Black_Measles": "No cure available. Remove severely infected vines. Protect pruning wounds. Use trunk renewal.",
    "Grape___Leaf_blight_Isariopsis_Leaf_Spot": "Apply copper-based fungicides. Improve drainage. Remove infected leaves.",
    "Grape___healthy": "No treatment required. Continue regular canopy management and monitoring.",
    # Orange
    "Orange___Haunglongbing_Citrus_greening": "No cure. Control Asian citrus psyllid vector. Remove infected trees. Use certified disease-free nursery stock.",
    # Peach
    "Peach___Bacterial_spot": "Apply copper sprays during dormancy. Use resistant varieties. Avoid overhead irrigation.",
    "Peach___healthy": "No treatment required. Maintain pruning and nutrition schedule.",
    # Pepper
    "Pepper_bell___Bacterial_spot": "Use copper-based bactericides. Plant resistant varieties. Practice crop rotation. Avoid working in wet fields.",
    "Pepper_bell___healthy": "No treatment required. Continue monitoring for early disease signs.",
    # Potato
    "Potato___Early_blight": "Apply chlorothalonil or mancozeb fungicides. Practice crop rotation. Remove infected plant debris.",
    "Potato___Late_blight": "Apply fungicides (metalaxyl). Destroy infected plants immediately. Use certified seed potatoes.",
    "Potato___healthy": "No treatment required. Monitor for blight symptoms especially in wet conditions.",
    # Raspberry
    "Raspberry___healthy": "No treatment required. Maintain cane management and proper spacing.",
    # Squash
    "Squash___Powdery_mildew": "Apply sulfur or potassium bicarbonate fungicides. Improve air flow. Use resistant varieties.",
    # Strawberry
    "Strawberry___Leaf_scorch": "Remove infected leaves. Apply fungicides. Improve air circulation. Avoid overhead watering.",
    "Strawberry___healthy": "No treatment required. Maintain proper mulching and irrigation practices.",
    "Strawberry___Neopestalotiopsis": "Remove and destroy infected plants and debris. Apply effective fungicides (such as thiram, fludioxonil, or copper-based products). Avoid overhead irrigation to reduce canopy wetness, and use clean, certified disease-free runners.",
    # Tomato
    "Tomato___Bacterial_spot": "Apply copper sprays. Use disease-free seeds. Practice crop rotation. Remove infected plants.",
    "Tomato___Early_blight": "Apply chlorothalonil or copper fungicides. Mulch around plants. Remove lower infected leaves.",
    "Tomato___Late_blight": "Apply fungicides immediately (chlorothalonil, mancozeb). Destroy severely infected plants. Improve air circulation.",
    "Tomato___Leaf_Mold": "Improve ventilation in greenhouses. Apply fungicides. Reduce humidity. Use resistant varieties.",
    "Tomato___Septoria_leaf_spot": "Remove infected lower leaves. Apply fungicides. Mulch to prevent splash. Practice crop rotation.",
    "Tomato___Spider_mites_Two-spotted_spider_mite": "Apply miticides or insecticidal soap. Increase humidity. Introduce predatory mites.",
    "Tomato___Target_Spot": "Apply fungicides (chlorothalonil). Improve air circulation. Remove infected leaves. Rotate crops.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "No cure. Control whitefly vectors. Remove infected plants. Use resistant varieties.",
    "Tomato___Tomato_mosaic_virus": "No cure. Remove infected plants. Disinfect tools. Use resistant varieties. Wash hands before handling.",
    "Tomato___healthy": "No treatment required. Maintain regular monitoring, staking, and proper watering.",
}


class TFDiseaseVisionService:
    """TensorFlow-based disease detection inference service."""

    def __init__(self):
        self.model = None
        self.class_names = None
        self.class_mapping = None
        self.model_loaded = False
        self.image_size = 224

    def load_model(self) -> bool:
        """Load the trained TensorFlow model and class mapping."""
        if self.model_loaded:
            return True

        if not TF_AVAILABLE:
            print("[WARN] TensorFlow not available. TF inference disabled.")
            return False

        model_dir = config.MODELS_DIR / "disease_vision_tf"

        # Try best model first, then final
        model_path = model_dir / "best_model.keras"
        if not model_path.exists():
            model_path = model_dir / "final_model.keras"

        if not model_path.exists():
            print(f"[WARN] TF model not found at {model_dir}")
            return False

        try:
            # Set thread constraints on TensorFlow to keep memory overhead minimal on CPU (Render)
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)

            self.model = keras.models.load_model(str(model_path))
            with model_path.open("rb") as artifact:
                self.model_version = hashlib.file_digest(artifact, "sha256").hexdigest()
            model_size = model_path.stat().st_size / 1e6
            print(f"[OK] TF EfficientNetB0 model loaded ({model_size:.1f} MB)")
            
            # Proactively collect garbage to clean up memory overhead from model compilation/loading
            import gc
            gc.collect()
        except Exception as e:
            print(f"[ERROR] Failed to load TF model: {e}")
            return False

        # Load class mapping
        mapping_path = model_dir / "class_mapping.json"
        if mapping_path.exists():
            with open(mapping_path) as f:
                self.class_mapping = json.load(f)
            
            # Support both flat list format and nested dict metadata format
            self.class_names = []
            for i in range(len(self.class_mapping)):
                item = self.class_mapping[str(i)]
                if isinstance(item, dict):
                    self.class_names.append(item.get("class_name", f"class_{i}"))
                else:
                    self.class_names.append(str(item))
            print(f"[OK] Loaded {len(self.class_names)} class labels")
        else:
            print("[WARN] Class mapping not found. Using numeric indices.")
            self.class_names = [str(i) for i in range(36)]

        self.model_loaded = True
        return True

    def process_image(self, file_bytes: bytes) -> np.ndarray:
        """Preprocess raw image bytes into a model-ready tensor."""
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        image = image.resize((self.image_size, self.image_size))
        img_array = np.array(image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dim
        return img_array

    def _find_treatment(self, class_name: str) -> str:
        """Find treatment recommendation using flexible matching."""
        # Direct match
        if class_name in DISEASE_TREATMENTS:
            return DISEASE_TREATMENTS[class_name]

        # Fuzzy match (try without exact underscoring)
        normalized = class_name.lower().replace(" ", "_")
        for key, val in DISEASE_TREATMENTS.items():
            if normalized in key.lower().replace(" ", "_"):
                return val

        return "Consult a plant pathologist for specific treatment recommendations."

    def get_gradcam_bounding_box(self, input_tensor: np.ndarray, class_index: int) -> dict | None:
        """Generate a bounding box using Grad-CAM."""
        try:
            if not hasattr(self, 'gradcam_model'):
                last_conv_layer = self.model.get_layer('top_activation')
                self.gradcam_model = tf.keras.models.Model(
                    self.model.inputs,
                    [last_conv_layer.output, self.model.output]
                )
            
            with tf.GradientTape() as tape:
                conv_outputs, predictions = self.gradcam_model([input_tensor])
                loss = predictions[:, class_index]
            
            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            heatmap = tf.maximum(heatmap, 0)
            max_val = tf.math.reduce_max(heatmap)
            if max_val == 0:
                return None
            
            heatmap = heatmap / max_val
            heatmap = heatmap.numpy()
            
            threshold = 0.5
            y_indices, x_indices = np.where(heatmap > threshold)
            
            if len(y_indices) == 0 or len(x_indices) == 0:
                return None
            
            hm_height, hm_width = heatmap.shape
            top = float(np.min(y_indices)) / hm_height
            bottom = float(np.max(y_indices) + 1) / hm_height
            left = float(np.min(x_indices)) / hm_width
            right = float(np.max(x_indices) + 1) / hm_width
            
            return {
                "top": f"{top * 100:.1f}%",
                "left": f"{left * 100:.1f}%",
                "width": f"{(right - left) * 100:.1f}%",
                "height": f"{(bottom - top) * 100:.1f}%"
            }
        except Exception as e:
            print(f"[ERROR] Grad-CAM failed: {e}")
            return None

    def predict(self, file_bytes: bytes) -> dict:
        """
        Run inference and return structured predictions.

        Returns:
            dict with keys: primary_diagnosis, confidence_score, crop_type,
            treatment_recommendation, all_probabilities, model, num_classes
        """
        if not self.model_loaded:
            if not self.load_model():
                return {
                    "error": "TensorFlow model not available",
                    "primary_diagnosis": "Unknown",
                    "confidence_score": 0.0,
                }

        # Preprocess
        input_tensor = self.process_image(file_bytes)

        # Predict (using direct callable to avoid memory leaks associated with model.predict in FastAPI)
        predictions = self.model(input_tensor, training=False)
        probabilities = predictions[0].numpy()

        # Sort by probability (descending)
        sorted_indices = np.argsort(probabilities)[::-1]

        results = []
        for idx in sorted_indices:
            raw_name = self.class_names[idx] if idx < len(self.class_names) else f"class_{idx}"
            
            # Format nicely: "Apple___Apple_scab" -> "Apple Apple scab"
            if "___" in raw_name:
                crop, disease = raw_name.split("___", 1)
                if disease.lower() == "healthy":
                    formatted_name = f"Healthy {crop}"
                else:
                    formatted_name = f"{crop} {disease.replace('_', ' ')}"
            else:
                formatted_name = raw_name.replace("_", " ")

            results.append({
                "disease": formatted_name,
                "probability": round(float(probabilities[idx]), 4),
                "raw_disease": raw_name
            })

        primary = results[0]
        primary_name = primary["disease"]
        raw_primary = primary["raw_disease"]

        # Extract crop name
        crop_name = raw_primary.split("___")[0] if "___" in raw_primary else raw_primary.split("_")[0]

        # Get treatment
        treatment = self._find_treatment(raw_primary)

        # Determine if healthy
        is_healthy = "healthy" in primary_name.lower()

        # Generate Grad-CAM bounding box
        bbox = self.get_gradcam_bounding_box(input_tensor, sorted_indices[0])

        return {
            "primary_diagnosis": primary_name,
            "confidence_score": primary["probability"],
            "crop_type": crop_name,
            "is_healthy": is_healthy,
            "treatment_recommendation": treatment,
            "all_probabilities": results[:10],  # Top 10 predictions
            "bounding_box": bbox,
            "model": "EfficientNetB0 (TensorFlow)",
            "model_version": self.model_version,
            "num_classes": len(self.class_names),
        }


# ─── Singleton Instance ──────────────────────────────────────────────────
tf_vision_service = TFDiseaseVisionService()
