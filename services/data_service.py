"""
PlantIQ AI Brain - Data Service
Fetch and transform Supabase data into Pandas DataFrames for ML models.
"""
import hashlib
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from services.supabase_client import create_scoped_supabase, get_supabase

logger = logging.getLogger("plantiq.data_service")

_SEVERITY_PROBABILITY = {
    "critical": 0.9,
    "severe": 0.85,
    "high": 0.75,
    "moderate": 0.55,
    "medium": 0.5,
    "mild": 0.3,
    "low": 0.2,
}


def _utcnow_naive() -> pd.Timestamp:
    """Return current UTC timestamp without timezone info for consistent pandas math."""
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))


def _col(df: pd.DataFrame, name: str, default: Any = None) -> pd.Series:
    """Return column as a Series aligned to df.index, or a filled Series if absent."""
    if name in df.columns:
        return df[name]
    return pd.Series([default] * len(df), index=df.index)


def _nested(df: pd.DataFrame, parent_col: str, key: str, default: Any = None) -> pd.Series:
    """Safely extract a field from a column containing nested dicts."""
    if parent_col not in df.columns:
        return pd.Series([default] * len(df), index=df.index)
    return df[parent_col].apply(lambda x: x.get(key, default) if isinstance(x, dict) and x.get(key) is not None else default)


def _to_utc_naive(series: pd.Series, fallback: Optional[pd.Timestamp] = None) -> pd.Series:
    """Parse timestamps into tz-naive UTC datetime64[ns] Series."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True).dt.tz_localize(None)
    if fallback is not None:
        parsed = parsed.fillna(fallback)
    return parsed


def _to_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    """Convert a Series to float, replacing non-numeric or missing values with default."""
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


class DataService:
    """Service to fetch real-time data from Supabase for a specific nursery."""

    def __init__(self):
        self._cache: Dict[Tuple[str, str], Dict[str, pd.DataFrame]] = {}
        self._cache_timestamp: Dict[Tuple[str, str], datetime] = {}
        self._cache_lock = threading.Lock()
        self.CACHE_TTL_MINUTES = 5

    @staticmethod
    def _cache_scope(token: Optional[str]) -> str:
        if not token:
            return "anon"
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]

    def _should_refresh(self, cache_key: Tuple[str, str]) -> bool:
        if cache_key not in self._cache_timestamp:
            return True
        elapsed = datetime.now(timezone.utc) - self._cache_timestamp[cache_key]
        return elapsed.total_seconds() > self.CACHE_TTL_MINUTES * 60

    def invalidate_cache(self, nursery_id: Optional[str] = None) -> None:
        """Clear cached nursery data (all nurseries or a specific nursery_id)."""
        with self._cache_lock:
            if nursery_id is None:
                self._cache.clear()
                self._cache_timestamp.clear()
            else:
                keys = [k for k in self._cache if k[0] == nursery_id]
                for k in keys:
                    self._cache.pop(k, None)
                    self._cache_timestamp.pop(k, None)

    def _get_client(self, token: Optional[str]):
        return create_scoped_supabase(token) if token else get_supabase()

    def load_nursery_data(
        self,
        nursery_id: str,
        force_refresh: bool = False,
        token: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch all operational data from Supabase for a specific nursery and convert to DataFrames."""
        cache_key = (nursery_id, self._cache_scope(token))
        with self._cache_lock:
            if not force_refresh and not self._should_refresh(cache_key):
                return {k: df.copy() for k, df in self._cache[cache_key].items()}

        supabase = self._get_client(token)
        now_ts = _utcnow_naive()

        try:
            def safe_fetch(table: str, select: str = "*", eq_col: Optional[str] = "nursery_id") -> List[Dict]:
                try:
                    query = supabase.table(table).select(select)
                    if eq_col:
                        query = query.eq(eq_col, nursery_id)
                    res = query.execute()
                    return res.data if res.data else []
                except Exception as exc:
                    logger.warning("Supabase skipped %s: %s", table, exc)
                    return []

            def fetch_diseases_for_plants(plant_ids: List[str]) -> List[Dict]:
                if not plant_ids:
                    return []
                plant_id_set = set(plant_ids)
                rows: List[Dict] = []
                chunk_size = 200
                try:
                    for idx in range(0, len(plant_ids), chunk_size):
                        chunk = plant_ids[idx:idx + chunk_size]
                        res = (
                            supabase.table("disease_detections")
                            .select("*, plants(zone_id)")
                            .in_("plant_id", chunk)
                            .execute()
                        )
                        if res.data:
                            rows.extend(res.data)
                    return rows
                except AttributeError:
                    # Fallback for test doubles that do not implement .in_()
                    all_rows = safe_fetch("disease_detections", "*, plants(zone_id)", eq_col=None)
                    return [d for d in all_rows if d.get("plant_id") in plant_id_set]
                except Exception as exc:
                    logger.warning("Supabase skipped disease_detections: %s", exc)
                    return []

            # 1. Fetch Plants
            plants_raw = safe_fetch("plants", "*, plant_varieties(name, growth_rate), zones(name)")
            if not plants_raw:
                # Fallback if plant_varieties lacks growth_rate in hosted schema
                plants_raw = safe_fetch("plants", "*, plant_varieties(name), zones(name)")

            # 2. Fetch IoT Readings
            iot_raw = safe_fetch("iot_readings", "*, iot_sensors(zone_id)")

            # 3. Fetch Diseases scoped to this nursery's plants
            plant_ids = [p["id"] for p in plants_raw if isinstance(p, dict) and p.get("id")]
            disease_raw = fetch_diseases_for_plants(plant_ids)

            # 4. Fetch Grafts, Attendance, Tasks, Sales, Inventory
            graft_raw = safe_fetch("plant_grafts")
            att_raw = safe_fetch("attendance", "*, workers(full_name)")
            task_raw = safe_fetch("tasks")
            sales_raw = safe_fetch("orders", "*, order_items(variety_name, quantity, unit_price)")
            inv_raw = safe_fetch("inventory")

            # ─── DATA TRANSFORMATIONS ────────────────────────────────────
            plant_df = self._transform_plants(plants_raw, now_ts)
            growth_df = self._transform_growth(plant_df, now_ts)
            sensor_df = self._transform_sensors(iot_raw, now_ts)
            disease_df = self._transform_diseases(disease_raw)
            att_df = self._transform_attendance(att_raw, now_ts)
            worker_names = self._extract_worker_names(att_df)
            graft_df = self._transform_grafts(graft_raw, worker_names)
            task_df = self._transform_tasks(task_raw, worker_names, now_ts)
            sales_df = self._transform_sales(sales_raw, now_ts)
            inventory_df = self._transform_inventory(inv_raw, now_ts)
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

            with self._cache_lock:
                self._cache[cache_key] = db_data
                self._cache_timestamp[cache_key] = datetime.now(timezone.utc)

            logger.info("Fetched live data from Supabase for nursery: %s", nursery_id)
            return {k: df.copy() for k, df in db_data.items()}

        except Exception as exc:
            logger.error("Error fetching from Supabase for nursery %s: %s", nursery_id, exc)
            raise Exception(f"Database error: {exc}") from exc

    @staticmethod
    def _transform_plants(plants_raw: List[Dict], now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = [
            "plant_id", "variety_name", "zone_id", "zone_name", "stage",
            "health_status", "age_days", "current_height_cm", "expected_height_cm",
            "height_deviation_pct", "is_grafted", "graft_success", "growth_rate",
        ]
        if not plants_raw:
            return pd.DataFrame(columns=cols)

        p_df = pd.DataFrame(plants_raw)
        p_df["plant_id"] = _col(p_df, "id", "").fillna("").astype(str)
        p_df["variety_name"] = _nested(p_df, "plant_varieties", "name", "Unknown")
        p_df["growth_rate"] = _to_numeric(_nested(p_df, "plant_varieties", "growth_rate", 2.0), 2.0)
        p_df["zone_id"] = _col(p_df, "zone_id", "").fillna("").astype(str)
        p_df["zone_name"] = _nested(p_df, "zones", "name", "").astype(str)
        p_df["stage"] = _col(p_df, "stage", "seedling").fillna("seedling").astype(str)
        p_df["health_status"] = (
            _col(p_df, "current_health", "healthy")
            .fillna("healthy")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if "age_days" in p_df.columns:
            p_df["age_days"] = _to_numeric(p_df["age_days"], 30.0).astype(int)
        elif "planted_date" in p_df.columns:
            planted = _to_utc_naive(p_df["planted_date"])
            computed_age = (now_ts - planted).dt.days
            p_df["age_days"] = computed_age.fillna(30).clip(lower=0).astype(int)
        else:
            p_df["age_days"] = 30

        p_df["current_height_cm"] = _to_numeric(_col(p_df, "current_height_cm", 0.0), 0.0)
        if "expected_height_cm" in p_df.columns:
            p_df["expected_height_cm"] = _to_numeric(p_df["expected_height_cm"], 0.0)
        else:
            p_df["expected_height_cm"] = p_df["current_height_cm"]

        if "height_deviation_pct" in p_df.columns:
            p_df["height_deviation_pct"] = _to_numeric(p_df["height_deviation_pct"], 0.0)
        else:
            exp = p_df["expected_height_cm"]
            p_df["height_deviation_pct"] = 0.0
            valid_exp = exp > 0
            p_df.loc[valid_exp, "height_deviation_pct"] = (
                (p_df.loc[valid_exp, "current_height_cm"] - exp[valid_exp]) / exp[valid_exp] * 100.0
            ).round(1)

        if "parent_plant_id" in p_df.columns:
            p_df["is_grafted"] = p_df["parent_plant_id"].notna()
        elif "is_grafted" in p_df.columns:
            p_df["is_grafted"] = p_df["is_grafted"].fillna(False).astype(bool)
        else:
            p_df["is_grafted"] = False

        p_df["graft_success"] = _col(p_df, "graft_success", True).fillna(True).astype(bool)
        return p_df

    @staticmethod
    def _transform_growth(plant_df: pd.DataFrame, now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = [
            "plant_id", "measurement_date", "weekly_growth_cm",
            "health_score", "stress_indicators", "disease_detected",
        ]
        if plant_df.empty:
            return pd.DataFrame(columns=cols)

        health_scores = plant_df["health_status"].map({
            "healthy": 90,
            "at_risk": 60,
            "critical": 35,
        }).fillna(70)
        return pd.DataFrame({
            "plant_id": plant_df["plant_id"],
            "measurement_date": now_ts,
            "weekly_growth_cm": _to_numeric(_col(plant_df, "growth_rate", 2.0), 2.0),
            "health_score": health_scores,
            "stress_indicators": "none",
            "disease_detected": pd.NA,
        })

    @staticmethod
    def _transform_sensors(iot_raw: List[Dict], now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = [
            "timestamp", "zone_id", "zone_name", "temperature", "humidity",
            "soil_moisture", "light_intensity", "soil_ph", "rainfall_mm", "wind_speed_kmh",
        ]
        if not iot_raw:
            return pd.DataFrame(columns=cols)

        s_df = pd.DataFrame(iot_raw)
        s_df["timestamp"] = _to_utc_naive(_col(s_df, "timestamp", now_ts), fallback=now_ts)

        direct_zone = _col(s_df, "zone_id", None)
        nested_zone = _nested(s_df, "iot_sensors", "zone_id", "")
        s_df["zone_id"] = direct_zone.where(direct_zone.notna() & (direct_zone.astype(str) != ""), nested_zone)
        s_df["zone_id"] = s_df["zone_id"].fillna("").astype(str)

        if "type" in s_df.columns and "value" in s_df.columns:
            s_df["type"] = (
                s_df["type"]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"ph": "soil_ph", "moisture": "soil_moisture", "light": "light_intensity"})
            )
            s_df["value"] = pd.to_numeric(s_df["value"], errors="coerce")
            pivot = s_df.pivot_table(
                index=["timestamp", "zone_id"],
                columns="type",
                values="value",
                aggfunc="mean",
                dropna=False,
            ).reset_index()
            pivot.columns.name = None
        else:
            pivot = s_df

        defaults = {
            "temperature": 25.0,
            "humidity": 60.0,
            "soil_moisture": 50.0,
            "light_intensity": 20000.0,
            "soil_ph": 6.8,
            "rainfall_mm": 0.0,
            "wind_speed_kmh": 8.0,
        }
        if "ph" in pivot.columns and "soil_ph" not in pivot.columns:
            pivot["soil_ph"] = pivot["ph"]

        for col_name, default_val in defaults.items():
            pivot[col_name] = _to_numeric(_col(pivot, col_name, default_val), default_val)

        pivot["zone_name"] = _col(pivot, "zone_name", None)
        missing_name = pivot["zone_name"].isna() | (pivot["zone_name"].astype(str) == "")
        pivot.loc[missing_name, "zone_name"] = pivot.loc[missing_name, "zone_id"].apply(
            lambda z: f"Zone {z[-4:]}" if z else "Unassigned Zone"
        )
        return pivot

    @staticmethod
    def _transform_diseases(disease_raw: List[Dict]) -> pd.DataFrame:
        cols = [
            "plant_id", "zone_id", "disease", "disease_name",
            "probability", "severity", "treatment_applied", "treatment_success",
        ]
        if not disease_raw:
            return pd.DataFrame(columns=cols)

        d_df = pd.DataFrame(disease_raw)
        d_df["plant_id"] = _col(d_df, "plant_id", "").fillna("").astype(str)
        d_df["severity"] = _col(d_df, "severity", "mild").fillna("mild").astype(str).str.lower()
        d_df["treatment_applied"] = _col(d_df, "treatment_notes", None).notna()
        d_df["treatment_success"] = _col(d_df, "status", "").fillna("").astype(str).str.lower() == "cured"

        direct_zone = _col(d_df, "zone_id", "")
        nested_zone = _nested(d_df, "plants", "zone_id", "")
        d_df["zone_id"] = direct_zone.where(direct_zone.notna() & (direct_zone.astype(str) != ""), nested_zone)
        d_df["zone_id"] = d_df["zone_id"].fillna("").astype(str)

        name_col = None
        for candidate in ("disease_name", "disease", "detected_disease"):
            if candidate in d_df.columns:
                name_col = d_df[candidate].fillna("Unknown").astype(str)
                break
        if name_col is None:
            name_col = pd.Series(["Unknown"] * len(d_df), index=d_df.index)
        d_df["disease_name"] = name_col
        d_df["disease"] = name_col

        prob_series = None
        for candidate in ("probability", "confidence", "confidence_score"):
            if candidate in d_df.columns:
                prob_series = pd.to_numeric(d_df[candidate], errors="coerce")
                break
        if prob_series is None:
            prob_series = d_df["severity"].map(_SEVERITY_PROBABILITY).fillna(0.3)
        else:
            fallback_prob = d_df["severity"].map(_SEVERITY_PROBABILITY).fillna(0.3)
            prob_series = prob_series.fillna(fallback_prob)
            # Normalize percentage confidence (0-100) to 0-1 when needed
            over_one = prob_series > 1.0
            prob_series.loc[over_one] = prob_series.loc[over_one] / 100.0
        d_df["probability"] = prob_series.clip(lower=0.0, upper=1.0).astype(float)
        return d_df

    @staticmethod
    def _transform_attendance(att_raw: List[Dict], now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = ["worker_id", "worker_name", "date", "work_hours", "overtime_hours", "status", "is_late"]
        if not att_raw:
            return pd.DataFrame(columns=cols)

        a_df = pd.DataFrame(att_raw)
        a_df["worker_id"] = _col(a_df, "worker_id", "").fillna("").astype(str)
        a_df["worker_name"] = _nested(a_df, "workers", "full_name", "")
        missing_names = a_df["worker_name"].astype(str) == ""
        a_df.loc[missing_names, "worker_name"] = a_df.loc[missing_names, "worker_id"].apply(
            lambda wid: wid or "Unknown"
        )

        if "date" in a_df.columns:
            a_df["date"] = _to_utc_naive(a_df["date"], fallback=now_ts)
        elif "created_at" in a_df.columns:
            a_df["date"] = _to_utc_naive(a_df["created_at"], fallback=now_ts)
        else:
            a_df["date"] = now_ts

        a_df["work_hours"] = _to_numeric(_col(a_df, "work_hours", 0.0), 0.0)
        a_df["overtime_hours"] = a_df["work_hours"].apply(lambda x: max(0.0, x - 8.0))
        a_df["status"] = _col(a_df, "status", "present").fillna("present").astype(str).str.lower()
        a_df["is_late"] = _col(a_df, "is_late", False).fillna(False).astype(bool)
        return a_df

    @staticmethod
    def _extract_worker_names(att_df: pd.DataFrame) -> Dict[str, str]:
        if att_df.empty or "worker_id" not in att_df.columns or "worker_name" not in att_df.columns:
            return {}
        return (
            att_df[["worker_id", "worker_name"]]
            .dropna()
            .drop_duplicates("worker_id")
            .set_index("worker_id")["worker_name"]
            .to_dict()
        )

    @staticmethod
    def _transform_grafts(graft_raw: List[Dict], worker_names: Dict[str, str]) -> pd.DataFrame:
        cols = [
            "graft_id", "worker_id", "worker_name", "method", "success",
            "callus_formation_pct", "cambium_alignment_pct",
            "rootstock_age_days", "scion_freshness_days",
            "temperature_at_graft", "humidity_at_graft", "time_of_day",
        ]
        if not graft_raw:
            return pd.DataFrame(columns=cols)

        g_df = pd.DataFrame(graft_raw)
        g_df["graft_id"] = _col(g_df, "id", "").fillna("").astype(str)
        g_df["worker_id"] = _col(g_df, "worker_id", "Unknown").fillna("Unknown").astype(str)
        g_df["worker_name"] = g_df["worker_id"].map(worker_names).fillna(g_df["worker_id"])
        g_df["method"] = _col(g_df, "graft_method", "cleft_grafting").fillna("cleft_grafting").astype(str)
        union_status = _col(g_df, "union_status", "pending").fillna("pending").astype(str).str.lower()
        g_df["success"] = union_status == "successful"
        pct = union_status.apply(lambda status: 80.0 if status == "successful" else 30.0)
        if "callus_formation_pct" in g_df.columns:
            g_df["callus_formation_pct"] = pd.to_numeric(
                g_df["callus_formation_pct"], errors="coerce"
            ).fillna(pct).astype(float)
        else:
            g_df["callus_formation_pct"] = pct.astype(float)

        if "cambium_alignment_pct" in g_df.columns:
            g_df["cambium_alignment_pct"] = pd.to_numeric(
                g_df["cambium_alignment_pct"], errors="coerce"
            ).fillna(pct).astype(float)
        else:
            g_df["cambium_alignment_pct"] = pct.astype(float)
        g_df["rootstock_age_days"] = _to_numeric(_col(g_df, "rootstock_age_days", 180), 180).astype(int)
        g_df["scion_freshness_days"] = _to_numeric(_col(g_df, "scion_freshness_days", 1), 1).astype(int)
        g_df["temperature_at_graft"] = _to_numeric(_col(g_df, "temperature_at_graft", 23.0), 23.0)
        g_df["humidity_at_graft"] = _to_numeric(_col(g_df, "humidity_at_graft", 65.0), 65.0)
        g_df["time_of_day"] = _col(g_df, "time_of_day", "morning").fillna("morning").astype(str)
        return g_df

    @staticmethod
    def _transform_tasks(
        task_raw: List[Dict],
        worker_names: Dict[str, str],
        now_ts: pd.Timestamp,
    ) -> pd.DataFrame:
        cols = [
            "task_id", "worker_id", "worker_name", "status", "quality_score",
            "completed_at", "date", "estimated_hours", "actual_hours",
            "errors_count", "rework_needed", "task_type",
        ]
        if not task_raw:
            return pd.DataFrame(columns=cols)

        t_df = pd.DataFrame(task_raw)
        t_df["task_id"] = _col(t_df, "id", "").fillna("").astype(str)
        t_df["worker_id"] = _col(t_df, "assigned_to", "").fillna("").astype(str)
        t_df["worker_name"] = t_df["worker_id"].map(worker_names).fillna(
            t_df["worker_id"].apply(lambda wid: wid or "Unassigned")
        )
        t_df["status"] = _col(t_df, "status", "pending").fillna("pending").astype(str).str.lower()
        t_df["quality_score"] = _to_numeric(_col(t_df, "quality_score", 90.0), 90.0)

        if "completed_at" in t_df.columns:
            t_df["completed_at"] = _to_utc_naive(t_df["completed_at"], fallback=now_ts)
        elif "created_at" in t_df.columns:
            t_df["completed_at"] = _to_utc_naive(t_df["created_at"], fallback=now_ts)
        else:
            t_df["completed_at"] = now_ts

        t_df["date"] = t_df["completed_at"]
        t_df["estimated_hours"] = _to_numeric(_col(t_df, "estimated_hours", 2.0), 2.0)
        t_df["actual_hours"] = _to_numeric(_col(t_df, "actual_hours", 2.0), 2.0)
        t_df["errors_count"] = _to_numeric(_col(t_df, "errors_count", 0), 0).astype(int)
        t_df["rework_needed"] = _to_numeric(_col(t_df, "rework_needed", 0), 0).astype(int)
        t_df["task_type"] = _col(t_df, "task_type", "general").fillna("general").astype(str)
        return t_df

    @staticmethod
    def _transform_sales(sales_raw: List[Dict], now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = ["order_id", "date", "variety_name", "quantity", "unit_price", "total_amount", "amount_paid"]
        if not sales_raw:
            return pd.DataFrame(columns=cols)

        records: List[Dict] = []
        for order in sales_raw:
            items = order.get("order_items") or []
            is_paid = str(order.get("payment_status", "")).lower() == "paid"
            order_total = float(order.get("total_amount") or 0.0)
            if items:
                for item in items:
                    qty = int(item.get("quantity") or 0)
                    price = float(item.get("unit_price") or 0.0)
                    line_total = price * qty
                    records.append({
                        "order_id": order.get("id"),
                        "date": order.get("created_at"),
                        "variety_name": item.get("variety_name") or "Unknown",
                        "quantity": qty,
                        "unit_price": price,
                        "total_amount": line_total,
                        "amount_paid": line_total if is_paid else 0.0,
                    })
            elif order_total > 0:
                records.append({
                    "order_id": order.get("id"),
                    "date": order.get("created_at"),
                    "variety_name": "Mixed",
                    "quantity": 1,
                    "unit_price": order_total,
                    "total_amount": order_total,
                    "amount_paid": order_total if is_paid else 0.0,
                })

        if not records:
            return pd.DataFrame(columns=cols)
        sales_df = pd.DataFrame(records)
        sales_df["date"] = _to_utc_naive(sales_df["date"], fallback=now_ts)
        return sales_df

    @staticmethod
    def _transform_inventory(inv_raw: List[Dict], now_ts: pd.Timestamp) -> pd.DataFrame:
        cols = ["item_name", "closing_stock", "date", "consumed", "below_reorder", "unit_cost"]
        if not inv_raw:
            return pd.DataFrame(columns=cols)

        i_df = pd.DataFrame(inv_raw)
        i_df["item_name"] = _col(i_df, "name", "Unknown").fillna("Unknown").astype(str)
        i_df["closing_stock"] = _to_numeric(_col(i_df, "quantity", 0.0), 0.0)
        if "last_updated" in i_df.columns:
            i_df["date"] = _to_utc_naive(i_df["last_updated"], fallback=now_ts)
        elif "updated_at" in i_df.columns:
            i_df["date"] = _to_utc_naive(i_df["updated_at"], fallback=now_ts)
        elif "created_at" in i_df.columns:
            i_df["date"] = _to_utc_naive(i_df["created_at"], fallback=now_ts)
        else:
            i_df["date"] = now_ts

        i_df["consumed"] = _to_numeric(_col(i_df, "consumed", 5.0), 5.0)
        min_threshold = _to_numeric(_col(i_df, "min_threshold", 0.0), 0.0)
        i_df["below_reorder"] = i_df["closing_stock"] <= min_threshold
        i_df["unit_cost"] = _to_numeric(_col(i_df, "unit_cost", 50.0), 50.0)
        return i_df


# Singleton instance
data_service = DataService()
