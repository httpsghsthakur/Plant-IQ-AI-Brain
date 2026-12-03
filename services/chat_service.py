"""
PlantIQ AI Brain - Chat Service
Intelligent Advisor logic for answering nursery management queries.
"""
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import pandas as pd

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from services.data_service import data_service
from services.model_service import model_service


class ChatService:
    """Expert AI Advisor Chat logic."""

    def __init__(self):
        self.layman_mapping = {
            "thermal stress": "heat stress (it was getting too hot for the plants)",
            "walnut blight": "a tree sickness called Walnut Blight",
            "irrigation": "watering",
            "critical": "urgent and needs immediate attention",
            "anomaly": "something unusual in the sensors",
            "burnout": "overwork or fatigue",
        }

    def process_query(
        self,
        query: str,
        nursery_id: str,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze query and generate a layman-friendly expert response."""
        normalized_query = query.lower()

        # Load latest data
        try:
            data = data_service.load_nursery_data(nursery_id, token=token)
        except Exception as exc:
            return {
                "answer": "I'm having trouble connecting to the nursery database right now. Please check your connection.",
                "context": {"error": str(exc)},
            }

        if any(k in normalized_query for k in ("disease", "sick", "blight")):
            return self._generate_disease_advice(data)

        if any(k in normalized_query for k in ("water", "irrigation", "moist")):
            return self._generate_water_advice(data)

        if any(k in normalized_query for k in ("worker", "staff", "task")):
            return self._generate_worker_advice(data)

        if any(k in normalized_query for k in ("overall", "how is", "status", "health")):
            return self._generate_health_summary(data)

        # Default fallback
        return {
            "answer": (
                "I'm your PlantIQ Advisor. You can ask me about plant health, "
                "watering needs, worker tasks, or disease risks. How can I help you today?"
            ),
            "context": {"type": "help"},
        }

    def _generate_health_summary(self, data: Dict) -> Dict:
        """Overview of nursery health."""
        plants = data.get("plant_inventory")
        if plants is None or plants.empty:
            return {
                "answer": "I don't see any plants registered in the system yet. Once we add some, I can tell you how they're doing."
            }

        total = len(plants)
        healthy_pct = 0.0
        if "health_status" in plants.columns:
            healthy_pct = float((plants["health_status"] == "healthy").mean() * 100)

        answer = f"The nursery is looking pretty good! About {healthy_pct:.0f}% of your {total} plants are healthy. "
        if healthy_pct < 90:
            answer += "A few plants might need extra care, so review flagged zones soon."
        else:
            answer += "Everything is thriving."

        return {
            "answer": answer,
            "category": "health",
            "score": round(healthy_pct, 1),
        }

    def _generate_water_advice(self, data: Dict) -> Dict:
        """Advice on irrigation and moisture."""
        sensor_df = data.get("sensor")
        if sensor_df is None or sensor_df.empty:
            return {"answer": "I can't see any soil sensor readings right now. Check if the sensor nodes are online."}

        ordered = sensor_df.sort_values("timestamp") if "timestamp" in sensor_df.columns else sensor_df
        latest = ordered.iloc[-1]
        raw_moisture = latest.get("soil_moisture", 50.0)
        moisture = 50.0 if pd.isna(raw_moisture) else float(raw_moisture)

        if moisture < 35:
            answer = (
                f"The soil is looking dry (around {moisture:.0f}% moisture). "
                "I'd recommend starting a watering cycle soon to keep the roots hydrated."
            )
        elif moisture > 75:
            answer = (
                f"The soil is very wet ({moisture:.0f}% moisture). "
                "Consider pausing scheduled irrigation so the roots can breathe."
            )
        else:
            answer = f"Soil moisture is at {moisture:.0f}%, which is within a healthy range. No immediate change needed."

        return {"answer": answer, "category": "water", "soil_moisture": round(moisture, 1)}

    def _generate_worker_advice(self, data: Dict) -> Dict:
        """Advice on tasks and worker attendance."""
        tasks = data.get("task")
        if tasks is None or tasks.empty:
            return {"answer": "There are no open tasks recorded right now."}

        pending = int((tasks["status"] != "completed").sum()) if "status" in tasks.columns else len(tasks)
        answer = f"There are {pending} tasks that still need to be finished. "

        if pending > 5:
            answer += "The team is quite busy. Consider prioritizing the most urgent irrigation or grafting tasks."
        else:
            answer += "The team workload looks manageable."

        return {"answer": answer, "category": "workers", "pending_tasks": pending}

    def _generate_disease_advice(self, data: Dict) -> Dict:
        """Advice on diseases computed from actual sensor and disease records."""
        sensors = data.get("sensor")
        disease = data.get("disease")
        plants = data.get("plant_inventory")

        zone_ids = set()
        if plants is not None and not plants.empty and "zone_id" in plants.columns:
            zone_ids.update(str(z) for z in plants["zone_id"].dropna() if str(z).strip())
        if sensors is not None and not sensors.empty and "zone_id" in sensors.columns:
            zone_ids.update(str(z) for z in sensors["zone_id"].dropna() if str(z).strip())

        if not zone_ids and (disease is None or disease.empty):
            return {
                "answer": "No zone telemetry or disease detections are recorded yet. Add sensor or inspection records to assess disease risk.",
                "category": "disease",
            }

        top_risks = []
        for zid in sorted(zone_ids):
            risks = model_service.plant_health.assess_disease_risk(
                sensors if sensors is not None else pd.DataFrame(),
                disease if disease is not None else pd.DataFrame(),
                zid,
            )
            for risk in risks:
                if risk.get("risk_score", 0) >= 50:
                    top_risks.append(risk)

        if top_risks:
            top = max(top_risks, key=lambda r: r.get("risk_score", 0))
            return {
                "answer": (
                    f"Elevated risk of {top['disease_name']} detected in {top['zone_id']} "
                    f"(risk score {top['risk_score']}/100). Recommended next step: "
                    f"{top['recommended_actions'][0] if top.get('recommended_actions') else 'inspect the zone'}."
                ),
                "category": "disease",
                "risk": top,
            }

        return {
            "answer": "Based on current sensor and disease records, no high-risk disease alerts are active right now.",
            "category": "disease",
        }


# Singleton
chat_service = ChatService()
