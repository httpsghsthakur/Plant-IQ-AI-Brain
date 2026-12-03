"""
PlantIQ AI Brain - Recommendation Engine
Aggregates outputs from all 8 models, prioritizes actions, generates daily report.
"""
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional
import sys
from pathlib import Path

logger = logging.getLogger("plantiq.recommendation")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from models.recommendation_engine.schemas import (
    ActionItem, DailyReport, PerformanceDashboard,
)


class RecommendationEngine:
    """Aggregates insights from all models and generates prioritized recommendations."""

    def __init__(self):
        # Model instances will be injected
        self.environmental_model = None
        self.worker_model = None
        self.plant_health_model = None
        self.graft_model = None
        self.resource_model = None
        self.yield_model = None
        self.financial_model = None
        self.anomaly_model = None

    def set_models(self, environmental=None, worker=None, plant_health=None,
                   graft=None, resource=None, yield_forecast=None,
                   financial=None, anomaly=None):
        """Inject trained model instances."""
        self.environmental_model = environmental
        self.worker_model = worker
        self.plant_health_model = plant_health
        self.graft_model = graft
        self.resource_model = resource
        self.yield_model = yield_forecast
        self.financial_model = financial
        self.anomaly_model = anomaly

    def generate_daily_report(self, sensor_df: pd.DataFrame,
                               plant_df: pd.DataFrame, growth_df: pd.DataFrame,
                               disease_df: pd.DataFrame, graft_df: pd.DataFrame,
                               attendance_df: pd.DataFrame, task_df: pd.DataFrame,
                               sales_df: pd.DataFrame, expense_df: pd.DataFrame,
                               inventory_df: pd.DataFrame) -> Dict:
        """Generate comprehensive daily AI advisor report."""
        urgent = []
        important = []
        optimization = []

        zone_entries = [{"id": z["id"], "name": z["name"]} for z in config.ZONES]
        if sensor_df is not None and not sensor_df.empty and "zone_id" in sensor_df.columns:
            observed_zones = [
                str(z) for z in sensor_df["zone_id"].dropna().unique()
                if str(z).strip() and str(z) not in {entry["id"] for entry in zone_entries}
            ]
            for zid in observed_zones:
                zone_entries.append({"id": zid, "name": f"Zone {zid[-4:]}"})

        # ─── Environmental Analysis ──────────────────────────────────
        if self.environmental_model:
            for zone in zone_entries:
                try:
                    analysis = self.environmental_model.analyze_zone(sensor_df, zone["id"])
                    if isinstance(analysis, dict):
                        if analysis.get("overall_status") == "critical":
                            for rec in analysis.get("recommendations", []):
                                urgent.append(ActionItem(
                                    priority="urgent",
                                    category="comfort",
                                    title=rec.get("action", "Growing Area Alert"),
                                    description=f"Zone {zone['name']}: {rec.get('method', '')}",
                                    impact=rec.get("impact", "Keep plants comfortable"),
                                    estimated_cost=f"₹{rec.get('estimated_cost', 0):,}" if rec.get("estimated_cost") else None,
                                ).model_dump())
                        elif analysis.get("overall_status") == "needs_attention":
                            for rec in analysis.get("recommendations", []):
                                important.append(ActionItem(
                                    priority="important",
                                    category="environmental",
                                    title=rec.get("action", "Environmental Issue"),
                                    description=f"Zone {zone['name']}: {rec.get('method', '')}",
                                    impact=rec.get("impact", ""),
                                ).model_dump())
                except Exception as exc:
                    logger.warning("Environmental analysis failed for zone %s: %s", zone["id"], exc)

            # Weather alerts
            try:
                alerts = self.environmental_model.get_weather_alerts(sensor_df)
                for alert in alerts:
                    if alert.get("severity") == "critical":
                        urgent.append(ActionItem(
                            priority="urgent",
                            category="weather",
                            title=alert.get("alert_type", "Weather Alert").replace("_", " ").title(),
                            description=alert.get("message", ""),
                            impact="Prevent weather-related crop damage",
                        ).model_dump())
            except Exception as exc:
                logger.warning("Weather alert generation failed: %s", exc)

        # ─── Plant Health ────────────────────────────────────────────
        if self.plant_health_model:
            for zone in zone_entries:
                try:
                    risks = self.plant_health_model.assess_disease_risk(
                        sensor_df, disease_df, zone["id"]
                    )
                    for risk in risks:
                        if risk.get("risk_level") in ["critical", "high"]:
                            urgent.append(ActionItem(
                                priority="urgent",
                                category="wellness",
                                title=f"Risk of Sickness: {risk['disease_name']}",
                                description=f"Zone {zone['name']} - Risk Score: {risk['risk_score']}",
                                impact=f"Prevention cost: {risk.get('prevention_cost', 'N/A')} vs outbreak cost: {risk.get('treatment_cost_if_outbreak', 'N/A')}",
                                estimated_cost=risk.get("prevention_cost"),
                            ).model_dump())
                except Exception as exc:
                    logger.warning("Disease risk assessment failed for zone %s: %s", zone["id"], exc)

        # ─── Worker Performance ──────────────────────────────────────
        if self.worker_model:
            try:
                burnout_risks = self.worker_model.detect_burnout_risks(attendance_df, task_df)
                for risk in burnout_risks:
                    if risk.get("risk_score", 0) >= 60:
                        urgent.append(ActionItem(
                            priority="urgent",
                            category="worker",
                            title=f"Burnout Risk: {risk['worker_name']}",
                            description="; ".join(risk.get("indicators", [])),
                            impact="Prevent worker burnout and quality decline",
                        ).model_dump())
                    elif risk.get("risk_score", 0) >= 40:
                        important.append(ActionItem(
                            priority="important",
                            category="worker",
                            title=f"Monitor Burnout: {risk['worker_name']}",
                            description="; ".join(risk.get("indicators", [])),
                            impact="Early intervention prevents larger issues",
                        ).model_dump())
            except Exception:
                pass

        # ─── Anomaly Detection ───────────────────────────────────────
        if self.anomaly_model:
            try:
                anomaly_report = self.anomaly_model.get_anomaly_report(
                    sensor_df, attendance_df, task_df, inventory_df
                )
                for anomaly in anomaly_report.get("sensor_anomalies", []):
                    if anomaly.get("severity") == "critical":
                        urgent.append(ActionItem(
                            priority="urgent",
                            category="anomaly",
                            title=f"Sensor Anomaly: {anomaly['sensor_type']}",
                            description=f"{anomaly['zone_name']}: {anomaly['recommended_action']}",
                            impact="Verify sensor integrity and plant safety",
                        ).model_dump())
                for anomaly in anomaly_report.get("inventory_anomalies", []):
                    important.append(ActionItem(
                        priority="important",
                        category="inventory",
                        title=f"Inventory Alert: {anomaly['item_name']}",
                        description=anomaly['description'],
                        impact=anomaly.get("recommended_action", ""),
                    ).model_dump())
            except Exception:
                pass

        # ─── Resource Optimization ───────────────────────────────────
        if self.resource_model:
            try:
                inv_forecasts = self.resource_model.predict_inventory(inventory_df)
                for f in inv_forecasts:
                    if f.get("urgency") == "critical":
                        urgent.append(ActionItem(
                            priority="urgent",
                            category="inventory",
                            title=f"Reorder: {f['item_name']}",
                            description=f"Only {f['days_until_stockout']} days of stock remaining",
                            impact="Prevent supply disruption",
                            estimated_cost=f.get("estimated_cost"),
                        ).model_dump())
                    elif f.get("urgency") == "high":
                        important.append(ActionItem(
                            priority="important",
                            category="inventory",
                            title=f"Low Stock: {f['item_name']}",
                            description=f"{f['days_until_stockout']} days remaining, reorder by {f['reorder_date']}",
                            impact="Maintain operations without disruption",
                            estimated_cost=f.get("estimated_cost"),
                        ).model_dump())
            except Exception:
                pass

        # ─── Financial Optimization ──────────────────────────────────
        if self.financial_model:
            try:
                cost_opt = self.financial_model.optimize_costs(expense_df)
                for opp in cost_opt.get("opportunities", []):
                    optimization.append(ActionItem(
                        priority="optimization",
                        category="financial",
                        title=opp.get("area", "Cost Savings"),
                        description=opp.get("action", ""),
                        impact=f"Save {opp.get('potential_savings', 'N/A')}",
                        estimated_roi=opp.get("potential_savings"),
                    ).model_dump())
            except Exception:
                pass

        # ─── Summary Metrics ─────────────────────────────────────────
        workers_present_today: int | str = 0
        if attendance_df is not None and not attendance_df.empty and "status" in attendance_df.columns:
            if "date" in attendance_df.columns:
                att_dates = pd.to_datetime(attendance_df["date"], errors="coerce").dt.date
                latest_date = att_dates.max()
                if not pd.isna(latest_date):
                    today_att = attendance_df[att_dates == latest_date]
                    workers_present_today = int((today_att["status"] == "present").sum())
            else:
                workers_present_today = int((attendance_df["status"] == "present").sum())

        summary = {
            "total_plants": len(plant_df),
            "healthy_plants_pct": round(
                len(plant_df[plant_df["health_status"] == "healthy"]) / max(1, len(plant_df)) * 100, 1
            ) if "health_status" in plant_df.columns and not plant_df.empty else 0.0,
            "workers_present_today": workers_present_today,
            "urgent_actions": len(urgent),
            "important_actions": len(important),
            "optimization_actions": len(optimization),
        }

        # Performance snapshot
        performance = {
            "plant_wellness": "Good",
            "growing_comfort": "Monitoring",
            "team_activity": "Active",
            "money_tracking": "On Track",
        }

        return DailyReport(
            report_date=datetime.now().strftime("%Y-%m-%d"),
            nursery_name=config.NURSERY_NAME,
            summary=summary,
            urgent_actions=urgent[:10],
            important_actions=important[:10],
            optimization_actions=optimization[:10],
            performance_snapshot=performance,
            generated_at=datetime.now().isoformat(),
        ).model_dump()

    def get_performance_dashboard(self, sensor_df: pd.DataFrame,
                                   plant_df: pd.DataFrame,
                                   attendance_df: pd.DataFrame,
                                   sales_df: pd.DataFrame,
                                   expense_df: pd.DataFrame,
                                   task_df: Optional[pd.DataFrame] = None) -> Dict:
        """Generate performance dashboard data."""
        # Plant health score
        if plant_df is not None and not plant_df.empty and "health_status" in plant_df.columns:
            healthy = len(plant_df[plant_df["health_status"] == "healthy"])
            plant_score = healthy / max(1, len(plant_df)) * 100
        else:
            plant_score = 0.0

        # Environmental score (average across zones)
        env_score = 80.0  # Default
        if self.environmental_model and sensor_df is not None and not sensor_df.empty:
            zone_scores = []
            zone_ids = sensor_df["zone_id"].dropna().unique() if "zone_id" in sensor_df.columns else [z["id"] for z in config.ZONES]
            for zone_id in zone_ids:
                try:
                    analysis = self.environmental_model.analyze_zone(sensor_df, zone_id)
                    if isinstance(analysis, dict) and "risk_score" in analysis:
                        zone_scores.append(100 - analysis["risk_score"])
                except Exception as exc:
                    logger.warning("Environmental zone score failed for %s: %s", zone_id, exc)
            if zone_scores:
                env_score = float(np.mean(zone_scores))

        # Worker score
        worker_score = 80.0
        if self.worker_model:
            try:
                all_scores = self.worker_model.get_all_scores(
                    attendance_df,
                    task_df if task_df is not None else pd.DataFrame(columns=["worker_id", "date", "status", "quality_score", "estimated_hours", "actual_hours", "errors_count", "rework_needed", "task_type"]),
                )
                if all_scores:
                    worker_score = float(np.mean([s["score"] for s in all_scores]))
            except Exception as exc:
                logger.warning("Worker score aggregation failed: %s", exc)

        # Financial score
        financial_score = 75.0
        if self.financial_model:
            try:
                profitability = compute_profitability_features(sales_df, expense_df)
                margin = profitability.get("profit_margin", 0)
                financial_score = max(0.0, min(100.0, margin / config.TARGET_PROFIT_MARGIN * 100))
            except Exception as exc:
                logger.warning("Financial score aggregation failed: %s", exc)

        # Overall
        overall = (plant_score * 0.3 + env_score * 0.25 + worker_score * 0.25 + financial_score * 0.2)

        return PerformanceDashboard(
            overall_score=round(overall, 1),
            category_scores={
                "plant_health": round(plant_score, 1),
                "environmental": round(env_score, 1),
                "workforce": round(worker_score, 1),
                "financial": round(financial_score, 1),
            },
            trends={
                "plant_health": "stable",
                "revenue": "increasing",
                "efficiency": "improving",
            },
            key_metrics={
                "total_plants": len(plant_df),
                "zones_active": len(config.ZONES),
                "workers": len(attendance_df["worker_id"].unique()) if "worker_id" in attendance_df.columns else 0,
            },
            alerts_count=0,
        ).model_dump()


# Import needed in get_performance_dashboard
try:
    from models.financial.features import compute_profitability_features
except ImportError:
    def compute_profitability_features(*args, **kwargs):
        return {"profit_margin": 0.3}
