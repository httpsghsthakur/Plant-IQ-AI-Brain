import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

import config
from api.routes.lifecycle import router


ACTOR, NURSERY, OTHER_NURSERY, PLANT, OPERATION = (str(uuid4()) for _ in range(5))
PATH = f"/api/nurseries/{NURSERY}/plants/{PLANT}/lifecycle"
HEADERS = {"Authorization": "Bearer test-access-token"}


class LifecycleApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.role = "worker"
        self.nursery = NURSERY
        self.identity_status = 200
        self.rpc_error = None
        self.rpc_empty = False
        self.profile_exists = True
        self.rpc_calls = []
        self.identity_calls = 0
        self.profile_calls = 0
        self.event = {
            "position": 4,
            "operation_id": OPERATION,
            "previous_position": None,
            "actor_id": ACTOR,
            "nursery_id": NURSERY,
            "plant_id": PLANT,
            "new_stage": "graft_healing",
            "previous_stage": None,
            "reason": "Graft logged",
            "evidence": None,
            "verification_status": "unverified",
            "recorded_at": "2026-12-03T08:00:00Z",
        }
        app = FastAPI()
        app.include_router(router)
        original_async_client = httpx.AsyncClient
        self.client = original_async_client(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        def async_client(**kwargs):
            return original_async_client(transport=httpx.MockTransport(self.supabase), **kwargs)

        self.enterContext(patch.object(httpx, "AsyncClient", side_effect=async_client))
        self.enterContext(patch.multiple(
            config, SUPABASE_URL="https://supabase.example",
            SUPABASE_KEY="public-key", SUPABASE_SERVICE_ROLE_KEY="server-key",
        ))

    def supabase(self, request):
        if request.url.path == "/auth/v1/user":
            self.identity_calls += 1
            self.assertEqual(request.headers["authorization"], HEADERS["Authorization"])
            return httpx.Response(self.identity_status, json={"id": ACTOR})
        self.assertEqual(request.headers["authorization"], "Bearer server-key")
        if request.url.path == "/rest/v1/profiles":
            self.profile_calls += 1
            self.assertEqual(request.url.params["id"], f"eq.{ACTOR}")
            profile = {"role": self.role, "nursery_id": self.nursery}
            return httpx.Response(200, json=[profile] if self.profile_exists else [])
        self.rpc_calls.append((request.url.path, json.loads(request.content)))
        if self.rpc_error:
            return httpx.Response(self.rpc_error, json={"code": f"PT{self.rpc_error}"})
        if request.url.path.endswith("list_plant_lifecycle_events"):
            if self.rpc_empty:
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[self.event, {**self.event, "position": 3}])
        return httpx.Response(200, json=[self.event])

    async def record(self, **fields):
        data = {"operation_id": OPERATION, "new_stage": "graft_healing", "reason": " Graft logged "}
        return await self.client.post(PATH, headers=HEADERS, json={**data, **fields})

    async def test_token_required_and_rejected_token_stops_before_profile(self):
        self.assertEqual((await self.client.get(PATH)).status_code, 401)
        self.assertEqual(self.identity_calls, 0)
        self.identity_status = 401
        self.assertEqual((await self.client.get(PATH, headers=HEADERS)).status_code, 401)
        self.assertEqual(self.profile_calls, 0)

    async def test_missing_profile_and_generic_role_have_no_access(self):
        self.profile_exists = False
        self.assertEqual((await self.record()).status_code, 403)
        self.profile_exists = True
        self.role = "authenticated"
        self.assertEqual((await self.record()).status_code, 403)
        self.assertFalse(self.rpc_calls)

    async def test_identity_service_failure_does_not_authorize_requests(self):
        self.identity_status = 503
        self.assertEqual((await self.record()).status_code, 503)
        self.assertEqual(self.profile_calls, 0)
        self.assertFalse(self.rpc_calls)

    async def test_outside_nursery_and_unassigned_user_have_no_access(self):
        for nursery in (OTHER_NURSERY, None):
            with self.subTest(nursery=nursery):
                self.nursery = nursery
                self.assertEqual((await self.client.get(PATH, headers=HEADERS)).status_code, 403)
                self.assertEqual((await self.record()).status_code, 403)
        self.assertFalse(self.rpc_calls)

    async def test_viewer_can_page_but_cannot_write(self):
        self.role = "viewer"
        response = await self.client.get(PATH, headers=HEADERS, params={"limit": 1, "before_position": 5})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["next_before_position"], 4)
        self.assertEqual(len(response.json()["events"]), 1)
        self.assertEqual(self.rpc_calls[0][1]["p_before"], 5)
        self.assertEqual(self.rpc_calls[0][1]["p_limit"], 2)
        self.assertEqual((await self.record()).status_code, 403)
        self.assertEqual(len(self.rpc_calls), 1)

    async def test_write_binds_identity_and_trims_reason(self):
        response = await self.record()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["actor_id"], ACTOR)
        _, payload = self.rpc_calls[0]
        self.assertEqual(payload["p_actor"], ACTOR)
        self.assertEqual(payload["p_reason"], "Graft logged")
        self.assertEqual(payload["p_nursery"], NURSERY)
        self.assertEqual((await self.record(actor_id=str(uuid4()))).status_code, 422)
        self.assertEqual((await self.record(reason=" ")).status_code, 422)
        self.assertEqual((await self.record(new_stage="Graft healing")).status_code, 422)
        self.assertEqual(len(self.rpc_calls), 1)

    async def test_storage_conflict_and_missing_plant(self):
        for status in (409, 404):
            with self.subTest(status=status):
                self.rpc_error = status
                self.assertEqual((await self.record()).status_code, status)

    async def test_existing_plant_without_history_returns_empty_page(self):
        self.rpc_empty = True
        response = await self.client.get(PATH, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"events": [], "next_before_position": None})
