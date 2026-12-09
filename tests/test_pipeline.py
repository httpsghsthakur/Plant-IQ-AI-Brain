import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pandas as pd
from fastapi import FastAPI

import config
from main import app
from security.jwt_validator import CurrentUser, get_current_user
from security.rbac import resolve_permissions
from services.data_service import DataService
from services.model_service import model_service

NURSERY_A = str(uuid4())
NURSERY_B = str(uuid4())
ACTOR = str(uuid4())
PLANT_1 = str(uuid4())
ZONE_1 = str(uuid4())
WORKER_1 = str(uuid4())
GRAFT_1 = str(uuid4())


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeTableQuery:
    def __init__(self, rows):
        self._rows = list(rows)

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, col, val):
        self._rows = [r for r in self._rows if r.get(col) == val]
        return self

    def in_(self, col, vals):
        val_set = set(vals)
        self._rows = [r for r in self._rows if r.get(col) in val_set]
        return self

    def execute(self):
        return _FakeResponse(self._rows)


class _FakeSupabaseClient:
    def __init__(self, tables, auth_log=None):
        self._tables = tables
        self._auth_log = auth_log
        self.postgrest = MagicMock()
        if auth_log is not None:
            self.postgrest.auth.side_effect = lambda tok: auth_log.append(tok)

    def table(self, name):
        return _FakeTableQuery(self._tables.get(name, []))


def _populated_tables():
    return {
        "plants": [
            {
                "id": PLANT_1,
                "nursery_id": NURSERY_A,
                "zone_id": ZONE_1,
                "stage": "growing",
                "planted_date": "2026-06-01T00:00:00+00:00",
                "current_height_cm": 48.0,
                "plant_varieties": {"name": "Kashmiri Walnut", "growth_rate": 2.4},
                "zones": {"name": "Walnut Block 1"},
            }
        ],
        "iot_readings": [
            {
                "nursery_id": NURSERY_A,
                "timestamp": "2026-12-03T08:00:00+00:00",
                "type": "temperature",
                "value": 22.0,
                "iot_sensors": {"zone_id": ZONE_1},
            },
            {
                "nursery_id": NURSERY_A,
                "timestamp": "2026-12-03T08:00:00+00:00",
                "type": "humidity",
                "value": 82.0,
                "iot_sensors": {"zone_id": ZONE_1},
            },
            {
                "nursery_id": NURSERY_A,
                "timestamp": "2026-12-03T08:00:00+00:00",
                "type": "soil_moisture",
                "value": 34.0,
                "iot_sensors": {"zone_id": ZONE_1},
            },
        ],
        "disease_detections": [
            {
                "plant_id": PLANT_1,
                "disease_name": "Walnut Blight",
                "confidence": 88,
                "severity": "severe",
                "status": "active",
                "plants": {"zone_id": ZONE_1},
            },
            {
                "plant_id": str(uuid4()),
                "disease_name": "Other Nursery Disease",
                "confidence": 95,
                "severity": "critical",
                "plants": {"zone_id": str(uuid4())},
            },
        ],
        "plant_grafts": [
            {
                "id": GRAFT_1,
                "nursery_id": NURSERY_A,
                "worker_id": WORKER_1,
                "graft_method": "whip_and_tongue",
                "union_status": "successful",
            }
        ],
        "attendance": [
            {
                "nursery_id": NURSERY_A,
                "worker_id": WORKER_1,
                "date": "2026-12-03T00:00:00+00:00",
                "work_hours": 10.0,
                "status": "present",
                "workers": {"full_name": "Asha Devi"},
            }
        ],
        "tasks": [
            {
                "id": str(uuid4()),
                "nursery_id": NURSERY_A,
                "assigned_to": WORKER_1,
                "status": "pending",
                "completed_at": "2026-12-03T07:00:00+00:00",
                "task_type": "irrigation",
            }
        ],
        "orders": [
            {
                "id": "ord-1",
                "nursery_id": NURSERY_A,
                "created_at": "2026-12-01T10:00:00+00:00",
                "total_amount": 7500,
                "payment_status": "paid",
                "order_items": [
                    {"variety_name": "Kashmiri Walnut", "quantity": 2, "unit_price": 2500},
                    {"variety_name": "Chandler", "quantity": 1, "unit_price": 2500},
                ],
            },
            {
                "id": "ord-2",
                "nursery_id": NURSERY_A,
                "created_at": "2026-12-02T10:00:00+00:00",
                "total_amount": 1000,
                "payment_status": "pending",
                "order_items": None,
            },
        ],
        "inventory": [
            {
                "nursery_id": NURSERY_A,
                "name": "NPK 20-20-20",
                "quantity": 12,
                "min_threshold": 20,
            }
        ],
    }


class DataServicePipelineTests(unittest.TestCase):
    def test_transforms_real_supabase_payload_without_crashing_or_leaking(self):
        auth_tokens = []
        tables = _populated_tables()
        svc = DataService()
        with patch(
            "services.data_service.create_scoped_supabase",
            side_effect=lambda tok: _FakeSupabaseClient(tables, auth_tokens),
        ):
            data = svc.load_nursery_data(NURSERY_A, token="token-a")

        self.assertEqual(auth_tokens, [])
        plants = data["plant_inventory"]
        self.assertEqual(len(plants), 1)
        self.assertEqual(plants.iloc[0]["variety_name"], "Kashmiri Walnut")
        self.assertEqual(plants.iloc[0]["health_status"], "healthy")
        self.assertGreater(plants.iloc[0]["age_days"], 0)

        sensors = data["sensor"]
        self.assertEqual(sensors.iloc[0]["zone_id"], ZONE_1)
        self.assertEqual(sensors.iloc[0]["temperature"], 22.0)
        self.assertEqual(sensors.iloc[0]["humidity"], 82.0)
        self.assertEqual(sensors.iloc[0]["soil_moisture"], 34.0)
        self.assertIsNone(sensors["timestamp"].dt.tz)

        diseases = data["disease"]
        self.assertEqual(len(diseases), 1)
        self.assertEqual(diseases.iloc[0]["disease_name"], "Walnut Blight")
        self.assertAlmostEqual(diseases.iloc[0]["probability"], 0.88)

        tasks = data["task"]
        self.assertEqual(tasks.iloc[0]["worker_name"], "Asha Devi")
        self.assertEqual(data["graft"].iloc[0]["worker_name"], "Asha Devi")

        sales = data["sales"]
        self.assertEqual(len(sales), 3)
        self.assertEqual(sales["total_amount"].sum(), 8500.0)
        self.assertEqual(sales["amount_paid"].sum(), 7500.0)

        inventory = data["inventory"]
        self.assertIn("date", inventory.columns)
        self.assertTrue(bool(inventory.iloc[0]["below_reorder"]))

        # Mutating returned DataFrame does not mutate cached copy
        sales["total_amount"] = 0.0
        with patch(
            "services.data_service.create_scoped_supabase",
            side_effect=lambda tok: _FakeSupabaseClient(tables),
        ):
            cached = svc.load_nursery_data(NURSERY_A, token="token-a")
            self.assertEqual(cached["sales"]["total_amount"].sum(), 8500.0)


class EndToEndApiPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        model_service.load_all()
        self.role = "nursery_owner"
        self.nursery = NURSERY_A
        self.tables = _populated_tables()

        async def authorized_user():
            return CurrentUser(
                id=ACTOR,
                email="owner@plantiq.test",
                session_id="sess-1",
                nursery_id=self.nursery,
                role=self.role,
                permissions=resolve_permissions(self.role),
            )

        app.dependency_overrides[get_current_user] = authorized_user
        self.addCleanup(app.dependency_overrides.clear)
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )

    async def test_populated_nursery_all_analytics_and_advisor_routes_succeed(self):
        svc = DataService()
        with patch(
            "services.data_service.data_service", svc
        ), patch(
            "api.routes.dashboard.data_service", svc
        ), patch(
            "services.data_service.create_scoped_supabase",
            side_effect=lambda tok: _FakeSupabaseClient(self.tables),
        ), patch(
            "services.chat_service.data_service", svc
        ):
            headers = {"Authorization": "Bearer test-token"}
            params = {"nursery_id": NURSERY_A}

            get_paths = [
                "/api/ai/dashboard",
                "/api/ai/command-hero",
                "/api/ai/digital-twin",
                "/api/ai/disease-intelligence",
                "/api/ai/climate",
                "/api/ai/irrigation",
                "/api/ai/anomalies",
                "/api/ai/workforce",
                "/api/ai/financials",
                "/api/ai/yield-forecast",
                "/api/ai/pricing",
                "/api/ai/action-priority",
                "/api/ai/executive-insights",
                "/api/ai/model-observability",
                f"/api/ai/analyze/environment/{ZONE_1}",
                "/api/ai/analyze/environment",
                "/api/ai/optimize/irrigation",
                "/api/ai/alerts/weather",
                f"/api/ai/analyze/plant/{PLANT_1}",
                f"/api/ai/predict/disease-risk/{ZONE_1}",
                f"/api/ai/detect/stress/{PLANT_1}",
                f"/api/ai/predict/mortality/{PLANT_1}",
                f"/api/ai/analyze/zone-health/{ZONE_1}",
                "/api/ai/analyze/graft-workers",
                "/api/ai/optimize/graft-batch",
                f"/api/ai/monitor/graft/{GRAFT_1}",
                f"/api/ai/analyze/worker/{WORKER_1}",
                "/api/ai/analyze/workers",
                "/api/ai/predict/absenteeism",
                "/api/ai/predict/worker-burnout",
                "/api/ai/analyze/workload",
                "/api/ai/training-needs",
                "/api/ai/optimize/water",
                "/api/ai/optimize/fertilizer",
                "/api/ai/predict/inventory",
                "/api/ai/optimize/resources/summary",
                "/api/ai/forecast/production",
                "/api/ai/forecast/demand-supply",
                "/api/ai/forecast/quality",
                "/api/ai/analyze/financials",
                "/api/ai/forecast/cashflow",
                "/api/ai/optimize/costs",
                "/api/ai/recommend/pricing",
                "/api/ai/anomalies/report",
                "/api/ai/reports/daily",
                "/api/ai/reports/dashboard",
            ]

            for path in get_paths:
                with self.subTest(path=path):
                    res = await self.client.get(path, params=params, headers=headers)
                    self.assertEqual(res.status_code, 200, f"{path}: {res.text}")

            # Verify disease risk actually propagates into dashboard & disease-intelligence
            dash = (await self.client.get("/api/ai/dashboard", params=params, headers=headers)).json()
            self.assertEqual(dash["status"], "success")
            self.assertGreaterEqual(dash["summary"]["growing_areas"], 1)
            self.assertTrue(
                any(alert["id"].startswith("disease-") for alert in dash["urgent_care_alerts"]),
                f"Expected disease alert in dashboard: {dash}",
            )

            disease_intel = (await self.client.get("/api/ai/disease-intelligence", params=params, headers=headers)).json()
            self.assertTrue(len(disease_intel["radarData"]) > 0)
            self.assertTrue(len(disease_intel["highRiskDiseases"]) > 0)

            # Pricing uses variety_name when type is absent
            pricing = (await self.client.get("/api/ai/pricing", params=params, headers=headers)).json()
            self.assertEqual(pricing["products"][0]["name"], "Kashmiri Walnut Plant")

            # POST endpoints
            graft_res = await self.client.post(
                "/api/ai/predict/graft-success",
                params=params,
                headers=headers,
                json={
                    "worker_id": WORKER_1,
                    "method": "whip_and_tongue",
                    "rootstock_variety": "Kashmiri Walnut",
                    "scion_variety": "Chandler",
                },
            )
            self.assertEqual(graft_res.status_code, 200, graft_res.text)

            chat_res = await self.client.post(
                "/api/ai/chat",
                headers=headers,
                json={"query": "What is the disease status?", "nursery_id": NURSERY_A},
            )
            self.assertEqual(chat_res.status_code, 200, chat_res.text)
            self.assertIn("Walnut Blight", chat_res.json()["response"]["answer"])

    async def test_empty_nursery_returns_valid_responses_without_crashes(self):
        svc = DataService()
        empty_tables = {}
        with patch("services.data_service.data_service", svc), patch(
            "api.routes.dashboard.data_service", svc
        ), patch(
            "services.data_service.create_scoped_supabase",
            side_effect=lambda tok: _FakeSupabaseClient(empty_tables),
        ), patch("services.data_service.get_supabase", return_value=_FakeSupabaseClient(empty_tables)):
            headers = {"Authorization": "Bearer test-token"}
            params = {"nursery_id": NURSERY_A}
            for path in (
                "/api/ai/dashboard",
                "/api/ai/digital-twin",
                "/api/ai/disease-intelligence",
                "/api/ai/climate",
                "/api/ai/irrigation",
                "/api/ai/anomalies",
                "/api/ai/workforce",
                "/api/ai/financials",
                "/api/ai/yield-forecast",
                "/api/ai/pricing",
                "/api/ai/action-priority",
                "/api/ai/executive-insights",
                "/api/ai/optimize/graft-batch",
                "/api/ai/analyze/workers",
                "/api/ai/analyze/workload",
                "/api/ai/training-needs",
                "/api/ai/optimize/water",
                "/api/ai/optimize/fertilizer",
                "/api/ai/predict/inventory",
                "/api/ai/optimize/resources/summary",
                "/api/ai/forecast/production",
                "/api/ai/forecast/demand-supply",
                "/api/ai/forecast/quality",
                "/api/ai/analyze/financials",
                "/api/ai/forecast/cashflow",
                "/api/ai/optimize/costs",
                "/api/ai/recommend/pricing",
                "/api/ai/anomalies/report",
                "/api/ai/reports/daily",
                "/api/ai/reports/dashboard",
            ):
                with self.subTest(path=path):
                    res = await self.client.get(path, params=params, headers=headers)
                    self.assertEqual(res.status_code, 200, f"{path}: {res.text}")
                    # Verify JSON parses cleanly (no NaN)
                    json.loads(res.text)

    async def test_cross_tenant_and_unauthenticated_access_are_blocked(self):
        # Cross-tenant denied
        res_batch = await self.client.get(
            "/api/ai/optimize/graft-batch",
            params={"nursery_id": NURSERY_B},
            headers={"Authorization": "Bearer test-token"},
        )
        self.assertEqual(res_batch.status_code, 403)

        res_chat = await self.client.post(
            "/api/ai/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"query": "status", "nursery_id": NURSERY_B},
        )
        self.assertEqual(res_chat.status_code, 403)

        # Unauthenticated denied when dependency override removed
        app.dependency_overrides.clear()
        unauth_batch = await self.client.get("/api/ai/optimize/graft-batch", params={"nursery_id": NURSERY_A})
        self.assertEqual(unauth_batch.status_code, 401)
        unauth_chat = await self.client.post("/api/ai/chat", json={"query": "status", "nursery_id": NURSERY_A})
        self.assertEqual(unauth_chat.status_code, 401)

    async def test_auth_verify_logs_audit_record_with_expected_schema(self):
        with patch("api.routes.auth.audit_service.log_auth_event", new_callable=AsyncMock) as mock_audit:
            res = await self.client.post("/api/auth/verify", headers={"Authorization": "Bearer test-token"})
            self.assertEqual(res.status_code, 200)
            mock_audit.assert_awaited_once()
            self.assertIn("ip_address", mock_audit.await_args.kwargs)


class EnsembleModelTrainingTests(unittest.TestCase):
    def test_tabular_ensembles_train_and_validate_cleanly(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import pandas as pd
        from models.environmental.model import EnvironmentalModel
        from models.plant_health.model import PlantHealthModel
        from models.graft_prediction.model import GraftPredictionModel
        from models.worker_performance.model import WorkerPerformanceModel

        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. EnvironmentalModel
            dates = pd.date_range("2026-01-01", periods=30 * 24, freq="h")
            sensor_df = pd.DataFrame({
                "zone_id": ["Z1"] * len(dates),
                "timestamp": dates,
                "temperature": 22.0 + 4.0 * np.sin(np.arange(len(dates)) / 12.0) + rng.normal(0, 0.5, len(dates)),
                "humidity": 65.0 + rng.normal(0, 5.0, len(dates)),
                "soil_moisture": 50.0 + rng.normal(0, 4.0, len(dates)),
                "light_intensity": 500.0 + rng.normal(0, 50.0, len(dates)),
                "soil_ph": 6.5 + rng.normal(0, 0.2, len(dates)),
                "rainfall_mm": rng.uniform(0.0, 2.0, len(dates)),
                "wind_speed_kmh": rng.uniform(2.0, 12.0, len(dates)),
            })
            env_model = EnvironmentalModel()
            env_model.model_path = tmp_path / "env"
            env_metrics = env_model.train(sensor_df)
            self.assertTrue(env_model.is_trained)
            self.assertIn("temp_predictor_mae", env_metrics)
            self.assertGreater(env_metrics["validation_samples"], 0)

            # 2. PlantHealthModel
            n_plants = 40
            plant_ids = [f"P{i}" for i in range(n_plants)]
            current_h = rng.uniform(20.0, 120.0, n_plants)
            expected_h = current_h + rng.uniform(-5.0, 5.0, n_plants)
            varieties = rng.choice(["Chandler", "Kashmiri Walnut"], n_plants)
            plant_df = pd.DataFrame({
                "plant_id": plant_ids,
                "variety": varieties,
                "variety_name": varieties,
                "stage": rng.choice(["seedling", "grafted"], n_plants),
                "age_days": rng.integers(30, 300, n_plants),
                "current_height_cm": current_h,
                "expected_height_cm": expected_h,
                "height_deviation_pct": ((current_h - expected_h) / np.maximum(expected_h, 1.0)) * 100.0,
                "health_status": rng.choice(["healthy", "at_risk", "critical"], n_plants, p=[0.7, 0.2, 0.1]),
                "is_grafted": rng.choice([True, False], n_plants),
                "graft_success": rng.choice([True, False], n_plants),
            })
            growth_rows = []
            for pid in plant_ids:
                for week in range(4):
                    growth_rows.append({
                        "plant_id": pid,
                        "measurement_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=7 * week),
                        "weekly_growth_cm": float(rng.uniform(1.0, 5.0)),
                        "health_score": float(rng.uniform(60.0, 95.0)),
                        "stress_indicators": "none" if rng.random() > 0.2 else "heat",
                        "disease_detected": None if rng.random() > 0.15 else "Walnut Blight",
                    })
            growth_df = pd.DataFrame(growth_rows)
            disease_df = pd.DataFrame({
                "plant_id": plant_ids[:10],
                "severity": rng.choice(["mild", "moderate", "severe"], 10),
                "treatment_applied": [True] * 5 + [False] * 5,
                "treatment_success": [True] * 4 + [False] * 6,
                "disease_name": ["Walnut Blight"] * 10,
            })
            health_model = PlantHealthModel()
            health_model.model_path = tmp_path / "health"
            health_metrics = health_model.train(plant_df, growth_df, disease_df)
            self.assertTrue(health_model.is_trained)
            self.assertIn("growth_predictor_mae", health_metrics)

            # 3. GraftPredictionModel
            n_grafts = 60
            graft_df = pd.DataFrame({
                "graft_id": [f"G{i}" for i in range(n_grafts)],
                "worker_id": rng.choice(["W1", "W2", "W3"], n_grafts),
                "method": rng.choice(["cleft", "whip_tongue"], n_grafts),
                "variety": rng.choice(["Chandler", "Kashmiri Walnut"], n_grafts),
                "rootstock_age_days": rng.integers(120, 360, n_grafts),
                "scion_freshness_days": rng.uniform(0.5, 4.0, n_grafts),
                "temperature_at_graft": rng.uniform(18.0, 30.0, n_grafts),
                "humidity_at_graft": rng.uniform(50.0, 85.0, n_grafts),
                "callus_formation_pct": rng.uniform(50.0, 99.0, n_grafts),
                "cambium_alignment_pct": rng.uniform(55.0, 99.0, n_grafts),
                "time_of_day": rng.choice(["morning", "afternoon", "evening"], n_grafts),
                "success": rng.integers(0, 2, n_grafts),
            })
            graft_model = GraftPredictionModel()
            graft_model.model_path = tmp_path / "graft"
            graft_metrics = graft_model.train(graft_df)
            self.assertTrue(graft_model.is_trained)
            self.assertIn("top_features", graft_metrics)

            # 4. WorkerPerformanceModel
            w_dates = pd.date_range("2026-01-01", periods=15, freq="D")
            att_rows = []
            task_rows = []
            for wid in [f"W{i}" for i in range(1, 9)]:
                for d in w_dates:
                    att_rows.append({
                        "worker_id": wid,
                        "worker_name": f"Worker {wid}",
                        "date": d,
                        "status": rng.choice(["present", "present", "present", "absent"]),
                        "work_hours": float(rng.uniform(6.0, 10.0)),
                        "overtime_hours": float(rng.uniform(0.0, 2.5)),
                        "late_minutes": int(rng.integers(0, 20)),
                    })
                    task_rows.append({
                        "worker_id": wid,
                        "date": d,
                        "task_type": "grafting",
                        "status": "completed" if rng.random() > 0.1 else "pending",
                        "quality_score": float(rng.uniform(70.0, 99.0)),
                        "actual_minutes": float(rng.uniform(30.0, 90.0)),
                        "estimated_minutes": 60.0,
                    })
            worker_model = WorkerPerformanceModel()
            worker_model.model_path = tmp_path / "worker"
            worker_metrics = worker_model.train(pd.DataFrame(att_rows), pd.DataFrame(task_rows))
            self.assertTrue(worker_model.is_trained)
            self.assertGreater(worker_metrics["workers_analyzed"], 0)
            for name, m in (
                ("environmental", env_metrics),
                ("plant_health", health_metrics),
                ("graft_prediction", graft_metrics),
                ("worker_performance", worker_metrics),
            ):
                self.assertGreaterEqual(m["parameter_count"], 4_000_000, f"{name} below 4M params")

            # 5-8: ResourceOptimization, YieldForecasting, Financial, AnomalyDetection
            from models.resource_optimization.model import ResourceOptimizationModel
            from models.yield_forecasting.model import YieldForecastingModel
            from models.financial.model import FinancialModel
            from models.anomaly_detection.model import AnomalyDetectionModel

            inv_df = pd.DataFrame([
                {
                    "item_name": f"Item_{i}",
                    "category": "fertilizer",
                    "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=d),
                    "closing_stock": 100.0 - d * 2.0,
                    "consumed": 2.0,
                    "reorder_level": 20.0,
                    "unit_cost": 500.0,
                    "unit": "kg",
                }
                for i in range(6)
                for d in range(5)
            ])
            sales_df = pd.DataFrame({
                "order_id": [f"ORD-{i}" for i in range(20)],
                "date": pd.date_range("2026-01-01", periods=20, freq="D"),
                "variety_name": rng.choice(["Chandler", "Kashmiri Walnut"], 20),
                "quantity": rng.integers(5, 30, 20),
                "unit_price": rng.uniform(1800.0, 2600.0, 20),
                "total_amount": rng.uniform(10000.0, 60000.0, 20),
                "amount_paid": rng.uniform(8000.0, 60000.0, 20),
                "payment_status": "paid",
            })
            expense_df = pd.DataFrame({
                "date": pd.date_range("2026-01-01", periods=10, freq="D"),
                "category": rng.choice(["labor", "fertilizer", "utilities"], 10),
                "amount": rng.uniform(1000.0, 8000.0, 10),
            })

            res_model = ResourceOptimizationModel()
            res_model.model_path = tmp_path / "resource"
            res_metrics = res_model.train(inv_df, sensor_df)
            self.assertGreaterEqual(res_metrics["parameter_count"], 4_000_000)

            yield_model = YieldForecastingModel()
            yield_model.model_path = tmp_path / "yield"
            yield_metrics = yield_model.train(plant_df, sales_df)
            self.assertGreaterEqual(yield_metrics["parameter_count"], 4_000_000)

            fin_model = FinancialModel()
            fin_model.model_path = tmp_path / "financial"
            fin_metrics = fin_model.train(sales_df, expense_df)
            self.assertGreaterEqual(fin_metrics["parameter_count"], 4_000_000)

            anom_model = AnomalyDetectionModel()
            anom_model.model_path = tmp_path / "anomaly"
            anom_metrics = anom_model.train(sensor_df, pd.DataFrame(att_rows), pd.DataFrame(task_rows), inv_df)
            self.assertGreaterEqual(anom_metrics["parameter_count"], 4_000_000)

            from models.disease_vision.tf_cnn_model import create_model
            vision_model, _ = create_model(num_classes=6, backbone="EfficientNetV2S")
            combined_params = (
                vision_model.count_params()
                + env_metrics["parameter_count"]
                + health_metrics["parameter_count"]
                + graft_metrics["parameter_count"]
                + worker_metrics["parameter_count"]
                + res_metrics["parameter_count"]
                + yield_metrics["parameter_count"]
                + fin_metrics["parameter_count"]
                + anom_metrics["parameter_count"]
            )
            print(f"  [OK] Combined parameters across all 9 models: {combined_params:,}")
            self.assertGreaterEqual(combined_params, 100_000_000)


class DatasetCatalogTests(unittest.TestCase):
    def test_dataset_validator_removes_outliers_nulls_and_duplicates(self):
        import pandas as pd
        from training.dataset_catalog import validate_and_clean_dataframe

        raw = pd.DataFrame({
            "timestamp": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "zone_id": ["Z1", "Z1", "Z1", "Z1", "Z1"],
            "temperature": [22.0, 22.0, 999.0, None, 24.5],
            "humidity": [60.0, 60.0, 55.0, 50.0, 62.0],
        })
        cleaned, report = validate_and_clean_dataframe(
            raw,
            required_columns=["timestamp", "zone_id", "temperature", "humidity"],
            bounds={"temperature": (-25.0, 55.0), "humidity": (0.0, 100.0)},
            dedup_subset=["timestamp", "zone_id"],
        )
        self.assertEqual(report["status"], "PERFECT")
        self.assertEqual(report["final_rows"], 2)
        self.assertEqual(report["outliers_removed"]["temperature"], 1)
