"""
PlantIQ AI Brain — Model Registry
Manages model versions, metadata, and deployment status.
"""
import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import config

logger = logging.getLogger("plantiq.ml.registry")

class ModelRegistry:
    def __init__(self):
        self.registry_file = config.MODELS_DIR / "registry.json"
        self._ensure_registry()

    def _ensure_registry(self):
        """Create the registry file if it doesn't exist."""
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        if not self.registry_file.exists():
            self._save_registry({
                "version": "1.0",
                "last_updated": datetime.now().isoformat(),
                "models": {}
            })

    def _load_registry(self) -> Dict[str, Any]:
        """Load registry from disk."""
        try:
            with open(self.registry_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load model registry: {e}")
            return {"models": {}}

    def _save_registry(self, data: Dict[str, Any]):
        """Save registry to disk."""
        try:
            with open(self.registry_file, 'w') as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save model registry: {e}")

    def register_model(self, name: str, version: str, metrics: Dict[str, float], hyperparameters: Dict[str, Any], path: str):
        """Register a new model version."""
        registry = self._load_registry()
        
        if name not in registry["models"]:
            registry["models"][name] = {
                "active_version": version,
                "versions": {}
            }
            
        registry["models"][name]["versions"][version] = {
            "created_at": datetime.now().isoformat(),
            "metrics": metrics,
            "hyperparameters": hyperparameters,
            "path": str(path),
            "status": "staged" # active, staged, archived
        }
        
        registry["last_updated"] = datetime.now().isoformat()
        self._save_registry(registry)
        logger.info(f"Registered model {name} version {version}")

    def promote_model(self, name: str, version: str):
        """Promote a specific version to active status."""
        registry = self._load_registry()
        
        if name not in registry["models"] or version not in registry["models"][name]["versions"]:
            logger.error(f"Model {name} version {version} not found in registry")
            return False
            
        # Archive old active version
        old_active = registry["models"][name].get("active_version")
        if old_active and old_active in registry["models"][name]["versions"]:
            registry["models"][name]["versions"][old_active]["status"] = "archived"
            
        # Set new active version
        registry["models"][name]["active_version"] = version
        registry["models"][name]["versions"][version]["status"] = "active"
        
        registry["last_updated"] = datetime.now().isoformat()
        self._save_registry(registry)
        logger.info(f"Promoted model {name} version {version} to active")
        return True

    def get_active_model_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get metadata for the active version of a model."""
        registry = self._load_registry()
        
        if name not in registry["models"]:
            return None
            
        active_version = registry["models"][name].get("active_version")
        if not active_version:
            return None
            
        return registry["models"][name]["versions"].get(active_version)


# Singleton
model_registry = ModelRegistry()
