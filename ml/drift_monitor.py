"""
PlantIQ AI Brain — Data Drift Monitor
Calculates statistical drift between training data distributions and real-time inference data.
"""
import logging
import numpy as np
from typing import Dict, List, Any
from scipy.stats import ks_2samp

logger = logging.getLogger("plantiq.ml.drift")

class DriftMonitor:
    def __init__(self):
        self.reference_distributions: Dict[str, Dict[str, List[float]]] = {}
        self.p_value_threshold = 0.05
        
    def set_reference(self, model_name: str, feature_name: str, values: List[float]):
        """Set the baseline training distribution for a feature."""
        if model_name not in self.reference_distributions:
            self.reference_distributions[model_name] = {}
        self.reference_distributions[model_name][feature_name] = values

    def check_drift(self, model_name: str, feature_name: str, recent_values: List[float]) -> Dict[str, Any]:
        """
        Perform Kolmogorov-Smirnov test to detect data drift.
        Compares recent inference values against the reference training distribution.
        """
        if model_name not in self.reference_distributions or feature_name not in self.reference_distributions[model_name]:
            return {"drift_detected": False, "reason": "No reference distribution"}

        reference = self.reference_distributions[model_name][feature_name]
        
        if len(recent_values) < 30: # Need enough samples for statistical significance
            return {"drift_detected": False, "reason": "Insufficient recent samples"}

        # Perform KS test
        statistic, p_value = ks_2samp(reference, recent_values)
        
        is_drifting = p_value < self.p_value_threshold
        
        if is_drifting:
            logger.warning(
                f"Data drift detected on {model_name} feature '{feature_name}'. "
                f"p-value: {p_value:.4f}, KS-stat: {statistic:.4f}"
            )
            
            # Here we would typically trigger an alert to retraining pipelines
            # e.g. notify_ml_team("Drift detected", model_name, feature_name)
            
        return {
            "drift_detected": is_drifting,
            "p_value": float(p_value),
            "statistic": float(statistic)
        }

# Singleton
drift_monitor = DriftMonitor()
