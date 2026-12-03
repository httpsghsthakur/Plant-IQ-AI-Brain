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
