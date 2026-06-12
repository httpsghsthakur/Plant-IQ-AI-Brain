"""
PlantIQ AI Brain — Inference Logger
Records predictions for auditing, drift detection, and debugging.
"""
import logging
from datetime import datetime
from typing import Dict, Any, List

logger = logging.getLogger("plantiq.ml.inference")

class InferenceLogger:
    def __init__(self):
        self.enabled = True

    async def log_prediction(
        self, 
        model_name: str, 
        version: str, 
        nursery_id: str, 
        input_data: Dict[str, Any], 
        prediction: Any, 
        confidence: float, 
        latency_ms: float
    ):
        """
        Log an inference event. In production, this would write to a 
        timeseries database (e.g. InfluxDB) or object storage (S3) for MLOps.
        """
        if not self.enabled:
            return

        # Sanitize sensitive data from input if needed before logging
        safe_input = self._sanitize_input(input_data)
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model_name": model_name,
            "version": version,
            "nursery_id": nursery_id,
            "input_features": safe_input,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency_ms, 2)
        }
        
        # Log to application logs (will be picked up by Promtail/Loki or similar)
        logger.info(f"INFERENCE_EVENT: {log_entry}")
        
        # Also log to security audit if confidence is suspiciously low (adversarial attempt?)
        if confidence < 0.3:
            from security.ai_security import ai_security
            ai_security.log_inference("system", model_name, safe_input, confidence)

    def _sanitize_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Remove PII or overly large fields (like base64 images) before logging."""
        sanitized = {}
        for k, v in data.items():
            # Don't log raw image bytes or base64 strings
            if isinstance(v, str) and len(v) > 1000:
                sanitized[k] = "<TRUNCATED_LARGE_STRING>"
            elif isinstance(v, bytes):
                sanitized[k] = "<BINARY_DATA>"
            else:
                sanitized[k] = v
        return sanitized

# Singleton
inference_logger = InferenceLogger()
