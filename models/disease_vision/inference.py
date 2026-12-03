"""Route image classification to the bundled model or return an abstention."""

import logging
from math import isfinite
from threading import Lock

import config

logger = logging.getLogger(__name__)


def abstain(reason: str) -> dict:
    return {
        "primary_diagnosis": "Unknown",
        "confidence_score": None,
        "all_probabilities": [],
        "bounding_box": None,
        "diagnostic_status": "abstained",
        "reason": reason,
    }


def _crop_key(crop: str) -> str:
    return crop.strip().casefold().replace(" ", "_")


class UnifiedVisionService:
    def __init__(self):
        self._tf_service = None
        self._load_lock = Lock()
        self._load_attempted = False

    def _init_tf(self):
        with self._load_lock:
            if not config.VISION_MODEL_DIR:
                return None
            if not self._load_attempted:
                self._load_attempted = True
                try:
                    from .tf_inference import tf_vision_service

                    if tf_vision_service.load_model():
                        self._tf_service = tf_vision_service
                except Exception:
                    logger.exception("Failed to load the plant image classifier")
            return self._tf_service

    def predict(self, file_bytes: bytes, nursery_id: str | None = None, crop: str | None = None) -> dict:
        model = self._init_tf()
        if model is None:
            return abstain("classifier_unavailable")
        requested_crop = _crop_key(crop) if crop else None
        if requested_crop and requested_crop not in {
            _crop_key(label.split("___", 1)[0]) for label in model.class_names if "___" in label
        }:
            return abstain("unsupported_crop")
        result = model.predict(file_bytes)
        candidates = result.get("all_probabilities", [])
        if (
            not candidates
            or not all(
                "___" in candidate["raw_disease"]
                and isfinite(candidate["probability"])
                and 0 <= candidate["probability"] <= 1
                for candidate in candidates
            )
        ):
            return abstain("invalid_classifier_output")
        if requested_crop and _crop_key(candidates[0]["raw_disease"].split("___", 1)[0]) != requested_crop:
            return abstain("crop_mismatch")

        result["diagnostic_status"] = "image_candidate"
        result["calibration_status"] = "uncalibrated"
        result["treatment_recommendation"] = "Review the image candidate alongside a field inspection."
        return result


vision_service = UnifiedVisionService()
