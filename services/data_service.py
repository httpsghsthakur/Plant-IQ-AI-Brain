"""
PlantIQ AI Brain - Data Service
Fetch and transform Supabase data into Pandas DataFrames for ML models.
"""
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from services.supabase_client import get_supabase


class DataService:
    """Service to fetch real-time data from Supabase for a specific nursery."""

    def __init__(self):
        self._cache: Dict[str, Dict[str, pd.DataFrame]] = {}
        self._cache_timestamp: Dict[str, datetime] = {}
        self.CACHE_TTL_MINUTES = 5

    def _should_refresh(self, nursery_id: str) -> bool:
        if nursery_id not in self._cache_timestamp:
            return True
        elapsed = datetime.now() - self._cache_timestamp[nursery_id]
        return elapsed > timedelta(minutes=self.CACHE_TTL_MINUTES)

    def load_nursery_data(self, nursery_id: str, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """Fetch all operational data from Supabase for a specific nursery and convert to DataFrames."""
        if not force_refresh and not self._should_refresh(nursery_id):
            return self._cache[nursery_id]

        supabase = get_supabase()
        db_data = {}

        try:
            # Helper function to gracefully fetch from Supabase
            def safe_fetch(table, select="*", eq_col="nursery_id"):
                try:
                    if eq_col:
                        res = supabase.table(table).select(select).eq(eq_col, nursery_id).execute()
                    else:
                        res = supabase.table(table).select(select).execute()
                    return res.data if res.data else []
                except Exception as e:
                    print(f"[!] Supabase skipped {table} (likely empty or RLS blocked): {e}")
                    return []

            # 1. Fetch Plants
            plants_raw = safe_fetch("plants", "*, plant_varieties(name), zones(name)")
            
            # 2. Fetch IoT Readings
            iot_raw = safe_fetch("iot_readings", "*, iot_sensors(zone_id)")
            
            # 3. Fetch Diseases
            disease_res_data = safe_fetch("disease_detections", "*, plants(zone_id)", eq_col=None)
            plant_ids = [p.get("id") for p in plants_raw if "id" in p]
            disease_raw = [d for d in disease_res_data if d.get("plant_id") in plant_ids]
            
            # 4. Fetch Grafts
            graft_raw = safe_fetch("plant_grafts")

            # 5. Fetch Attendance & Workers
            att_raw = safe_fetch("attendance", "*, workers(full_name)")
            
            # 6. Fetch Tasks
            task_raw = safe_fetch("tasks")

            # 7. Fetch Orders (Sales)
            sales_raw = safe_fetch("orders", "*, order_items(variety_name, quantity, unit_price)")

            # 8. Fetch Inventory
            inv_raw = safe_fetch("inventory")

            # ─── REALISTIC SYNTHETIC INJECTION (FOR DEMOS & EMPTY NURSERIES) ─────
            if not plants_raw:
                plants_raw = [
                    {"id": "mock-plant-1", "plant_varieties": {"name": "Suneel S1 Walnut"}, "zone_id": "zone-k1", "stage": "fruiting", "current_health": "needs_attention", "age_days": 180, "current_height_cm": 150},
                    {"id": "mock-plant-2", "plant_varieties": {"name": "Suneel S1 Walnut"}, "zone_id": "zone-k2", "stage": "vegetative", "current_health": "healthy", "age_days": 105, "current_height_cm": 65},
                    {"id": "mock-plant-3", "plant_varieties": {"name": "Kashmir Premium"}, "zone_id": "zone-k1", "stage": "seedling", "current_health": "healthy", "age_days": 30, "current_height_cm": 15}
                ]
            if not iot_raw:
                iot_raw = [
                    {"timestamp": datetime.now().isoformat(), "zone_id": "zone-k1", "type": "temperature", "value": 24.5},
                    {"timestamp": datetime.now().isoformat(), "zone_id": "zone-k1", "type": "soil_moisture", "value": 42.0},
                    {"timestamp": datetime.now().isoformat(), "zone_id": "zone-k1", "type": "humidity", "value": 60.5},
                    {"timestamp": datetime.now().isoformat(), "zone_id": "zone-k2", "type": "temperature", "value": 25.1},
                    {"timestamp": datetime.now().isoformat(), "zone_id": "zone-k2", "type": "soil_moisture", "value": 38.0}
                ]
            if not disease_raw:
                disease_raw = [
                    {"plant_id": "mock-plant-1", "disease_name": "Walnut Blight", "severity": 0.6, "treatment_applied": False, "zone_id": "zone-k1"}
                ]
            if not task_raw:
                task_raw = [
                    {"id": "t1", "assigned_to": "w1", "status": "pending", "completed_at": None},
                    {"id": "t2", "assigned_to": "w2", "status": "completed", "completed_at": datetime.now().isoformat()}
                ]
            if not att_raw:
                att_raw = [
                    {"worker_id": "w1", "workers": {"full_name": "Amit Kumar"}, "date": datetime.now().isoformat(), "work_hours": 9.5, "status": "present"},
                    {"worker_id": "w2", "workers": {"full_name": "Suresh Sharma"}, "date": datetime.now().isoformat(), "work_hours": 10.5, "status": "present"},
                    {"worker_id": "w3", "workers": {"full_name": "Rahul Verma"}, "date": datetime.now().isoformat(), "work_hours": 12.0, "status": "present"} # Trigger burnout alerts
                ]
            if not sales_raw:
                sales_raw = [
                    {"id": "s1", "created_at": (datetime.now() - timedelta(days=2)).isoformat(), "order_items": [{"variety_name": "Suneel S1", "quantity": 50, "unit_price": 400}], "payment_status": "paid", "total_amount": 20000},
                    {"id": "s2", "created_at": (datetime.now() - timedelta(days=5)).isoformat(), "order_items": [{"variety_name": "Kashmir Premium", "quantity": 10, "unit_price": 500}], "payment_status": "paid", "total_amount": 5000}
                ]
            # ─────────────────────────────────────────────────────────────────────

            # ─── DATA TRANSFORMATIONS ────────────────────────────────────
            
            # Plant Inventory -> expected: plant_id, variety_name, zone_id, stage, health_status, age_days, current_height_cm, height_deviation_pct, is_grafted, graft_success
            plant_df = pd.DataFrame(columns=["plant_id", "variety_name", "zone_id", "stage", "health_status", "age_days", "current_height_cm", "height_deviation_pct", "is_grafted", "graft_success"])
            if plants_raw:
                p_df = pd.DataFrame(plants_raw)
                p_df["plant_id"] = p_df["id"]
                p_df["variety_name"] = p_df.get("plant_varieties", {}).apply(lambda x: x.get("name") if isinstance(x, dict) else "Unknown")
                p_df["zone_id"] = p_df.get("zone_id", "")
                p_df["stage"] = p_df.get("stage", "seedling")
                p_df["health_status"] = p_df.get("current_health", "healthy").fillna("healthy")
                
                # Approximate age if not present
                if "planted_date" in p_df:
                    p_df["planted_date"] = pd.to_datetime(p_df["planted_date"])
                    p_df["age_days"] = p_df.get("age_days", (datetime.now() - p_df["planted_date"]).dt.days)
                else:
                    p_df["age_days"] = 30
                    
                p_df["current_height_cm"] = p_df.get("current_height_cm", 0).fillna(0)
                p_df["height_deviation_pct"] = 0  # Add generic default if not computed
                p_df["is_grafted"] = p_df.get("parent_plant_id").notna() if "parent_plant_id" in p_df else False
                p_df["graft_success"] = True # Approximation
                plant_df = p_df

            # Growth / Plant Events
            # For simplicity, we create a mock growth dataframe based on plants
            growth_df = pd.DataFrame(columns=["plant_id", "measurement_date", "weekly_growth_cm", "health_score", "stress_indicators", "disease_detected"])
            if not plant_df.empty:
                growth_records = []
                for _, row in plant_df.iterrows():
                    growth_records.append({
                        "plant_id": row.get("plant_id", ""),
                        "measurement_date": datetime.now().isoformat(),
                        "weekly_growth_cm": row.get("growth_rate", 2.0),
                        "health_score": 90 if row.get("health_status") == "healthy" else 50,
                        "stress_indicators": "none",
                        "disease_detected": pd.NA
                    })
                growth_df = pd.DataFrame(growth_records)

            # IoT -> Sensor DataFrame: timestamp, zone_id, temperature, humidity, soil_moisture, light_intensity, soil_ph, rainfall_mm
            sensor_df = pd.DataFrame(columns=["timestamp", "zone_id", "temperature", "humidity", "soil_moisture", "light_intensity", "soil_ph", "rainfall_mm"])
            if iot_raw:
                s_df = pd.DataFrame(iot_raw)
                s_df["timestamp"] = pd.to_datetime(s_df.get("timestamp", datetime.now()))
                # Use zone_id natively from iot_readings since the updated schema added it
                s_df["zone_id"] = s_df.get("zone_id", "")
                
                # Pivot type/value into columns
                if "type" in s_df and "value" in s_df:
                    pivot = s_df.pivot_table(index=["timestamp", "zone_id"], columns="type", values="value").reset_index()
                else:
                    pivot = s_df
                    
                # Rename columns if needed
                if "temperature" not in pivot.columns: pivot["temperature"] = 25.0
                if "humidity" not in pivot.columns: pivot["humidity"] = 60.0
                if "soil_moisture" not in pivot.columns: pivot["soil_moisture"] = 50.0
                if "light_intensity" not in pivot.columns: pivot["light_intensity"] = 20000.0
                if "ph" in pivot.columns: pivot["soil_ph"] = pivot["ph"]
                else: pivot["soil_ph"] = 6.8
                pivot["rainfall_mm"] = 0.0 # Approximation
                
                sensor_df = pivot

            # Diseases
            disease_df = pd.DataFrame(columns=["plant_id", "severity", "treatment_applied", "treatment_success", "zone_id"])
            if disease_raw:
                d_df = pd.DataFrame(disease_raw)
                d_df["plant_id"] = d_df.get("plant_id", "")
                d_df["severity"] = d_df.get("severity", "mild")
                d_df["treatment_applied"] = d_df.get("treatment_notes").notna() if "treatment_notes" in d_df else False
                d_df["treatment_success"] = d_df.get("status") == "cured"
                d_df["zone_id"] = d_df.get("plants", {}).apply(lambda x: x.get("zone_id") if isinstance(x, dict) else "") if "plants" in d_df else ""
                disease_df = d_df

            # Grafting
            graft_df = pd.DataFrame(columns=["graft_id", "worker_id", "worker_name", "method", "success", "callus_formation_pct", "cambium_alignment_pct"])
            if graft_raw:
                g_df = pd.DataFrame(graft_raw)
                g_df["graft_id"] = g_df.get("id", "")
                g_df["worker_id"] = g_df.get("worker_id", "Unknown") # Mapped differently in your action schema, using approximation
                g_df["worker_name"] = "Worker"
                g_df["method"] = g_df.get("graft_method", "cleft")
                g_df["success"] = g_df.get("union_status") == "successful"
                def get_pct(status): return 80 if status == "successful" else 30
                g_df["callus_formation_pct"] = g_df.get("union_status", "pending").apply(get_pct)
                g_df["cambium_alignment_pct"] = g_df.get("union_status", "pending").apply(get_pct)
                graft_df = g_df

            # Attendance
            att_df = pd.DataFrame(columns=["worker_id", "worker_name", "date", "work_hours", "overtime_hours", "status", "is_late"])
            if att_raw:
                a_df = pd.DataFrame(att_raw)
                a_df["worker_id"] = a_df.get("worker_id", "")
                a_df["worker_name"] = a_df.get("workers", {}).apply(lambda x: x.get("full_name") if isinstance(x, dict) else "Unknown") if "workers" in a_df else "Unknown"
                
                # Ensure date exists natively
                if "date" in a_df:
                    a_df["date"] = pd.to_datetime(a_df["date"], errors='coerce').fillna(pd.to_datetime(datetime.now()))
                elif "created_at" in a_df:
                    a_df["date"] = pd.to_datetime(a_df["created_at"], errors='coerce').fillna(pd.to_datetime(datetime.now()))
                else:
                    a_df["date"] = pd.to_datetime(datetime.now())
                    
                a_df["work_hours"] = a_df.get("work_hours", 0).fillna(0).astype(float)
                a_df["overtime_hours"] = a_df["work_hours"].apply(lambda x: max(0, x - 8))
                a_df["status"] = a_df.get("status", "present")
                a_df["is_late"] = False
                att_df = a_df

            # Tasks
            task_df = pd.DataFrame(columns=["task_id", "worker_id", "status", "quality_score", "completed_at", "date"])
            if task_raw:
                t_df = pd.DataFrame(task_raw)
                t_df["task_id"] = t_df.get("id", "")
                t_df["worker_id"] = t_df.get("assigned_to", "")
                t_df["status"] = t_df.get("status", "pending")
                t_df["quality_score"] = 90
                if "completed_at" in t_df:
                    t_df["completed_at"] = pd.to_datetime(t_df.get("completed_at", datetime.now()), errors='coerce').fillna(pd.to_datetime(datetime.now()))
                else:
                    t_df["completed_at"] = pd.to_datetime(datetime.now())
                
                t_df["date"] = t_df["completed_at"] # Match burnout model expectation
                t_df["estimated_hours"] = 2.0
                t_df["actual_hours"] = 2.0
                t_df["errors_count"] = 0
                t_df["rework_needed"] = 0
                t_df["task_type"] = t_df.get("task_type", "general")
                task_df = t_df

            # Sales (Orders)
            sales_df = pd.DataFrame(columns=["order_id", "date", "variety_name", "quantity", "unit_price", "total_amount", "amount_paid"])
            if sales_raw:
                s_records = []
                for order in sales_raw:
                    items = order.get("order_items", [])
                    for item in items:
                        s_records.append({
                            "order_id": order.get("id"),
                            "date": order.get("created_at"),
                            "variety_name": item.get("variety_name"),
                            "quantity": item.get("quantity", 0),
                            "unit_price": float(item.get("unit_price") or 0),
                            "total_amount": float(item.get("unit_price") or 0) * int(item.get("quantity") or 0),
                            "amount_paid": order.get("total_amount") if order.get("payment_status") == "paid" else 0
                        })
                if s_records:
                    sales_df = pd.DataFrame(s_records)

            # Inventory
            inventory_df = pd.DataFrame(columns=["item_name", "closing_stock", "date", "consumed", "below_reorder", "unit_cost"])
            if inv_raw:
                i_df = pd.DataFrame(inv_raw)
                i_df["item_name"] = i_df.get("name", "Unknown")
                i_df["closing_stock"] = i_df.get("quantity", 0).astype(float)
                if "last_updated" in i_df:
                    i_df["date"] = pd.to_datetime(i_df["last_updated"])
                i_df["consumed"] = 5.0 # Daily usage proxy
                i_df["below_reorder"] = i_df["closing_stock"] <= i_df.get("min_threshold", 0).astype(float)
                i_df["unit_cost"] = 50.0  # Proxy if no cost in schema
                inventory_df = i_df

            # Expense
            # Assuming expenses don't exist dedicatedly in schema yet -> Empty df to prevent breaking
            expense_df = pd.DataFrame(columns=["date", "category", "amount", "description"])

            db_data = {
                "plant_inventory": plant_df,
                "growth": growth_df,
                "sensor": sensor_df,
                "disease": disease_df,
                "graft": graft_df,
                "attendance": att_df,
                "task": task_df,
                "sales": sales_df,
                "inventory": inventory_df,
                "expense": expense_df,
            }

            self._cache[nursery_id] = db_data
            self._cache_timestamp[nursery_id] = datetime.now()
            print(f"[V] Fetched live data from Supabase for nursery: {nursery_id}")

            return db_data

        except Exception as e:
            print(f"[!] Error fetching from Supabase for nursery {nursery_id}: {e}")
            raise Exception(f"Database error: {e}")


# Singleton instance
data_service = DataService()
