import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

from api.routes.biological import router
from security.jwt_validator import CurrentUser, get_current_user
from security.rbac import resolve_permissions

NURSERY, PLANT, ACTOR, SOURCE, OPERATION = (str(uuid4()) for _ in range(5))
PATH = f"/api/nurseries/{NURSERY}/plants/{PLANT}"
AS_OF = "2026-12-03T08:00:00Z"


def observation(position, observed_at, value):
    return {
        "position": position, "nursery_id": NURSERY, "plant_id": PLANT, "actor_id": ACTOR,
        "operation_id": str(uuid4()), "metric": "height_cm", "value": value,
        "uncertainty": 0.4, "method": "ruler", "notes": None, "observed_at": observed_at,
        "recorded_at": AS_OF,
    }


class BiologicalApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.role = "worker"
        self.nursery = NURSERY

        async def authorized_user():
            return CurrentUser(
                id=ACTOR, email="", session_id="", nursery_id=self.nursery,
                role=self.role, permissions=resolve_permissions(self.role),
            )

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_current_user] = authorized_user
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )
        self.rpc = self.enterContext(patch("api.routes.biological.plant_rpc", new_callable=AsyncMock))

    async def test_twin_preserves_source_and_calculates_only_observed_change(self):
        observations = [
            observation(3, "2026-12-02T08:00:00Z", 22),
            observation(2, "2026-12-02T08:00:00Z", 21),
            observation(1, "2026-11-30T08:00:00Z", 18),
        ]
        self.rpc.return_value = [{"snapshot": {
            "as_of": AS_OF, "lifecycle": None,
            "observations": {"height_cm": observations, "stem_diameter_mm": [], "inspection": []},
        }}]
        response = await self.client.get(f"{PATH}/digital-twin", params={"as_of": AS_OF})
        self.assertEqual(response.status_code, 200, response.text)
        snapshot = response.json()
        self.assertEqual(snapshot["observations"]["height_cm"]["source"], "measurement")
        self.assertEqual(snapshot["observations"]["inspection"]["source"], "human_observation")
        self.assertEqual(snapshot["observations"]["height_cm"]["records"][0]["uncertainty"], 0.4)
        self.assertEqual(snapshot["measured_growth"]["height_cm"], {
            "from_position": 1, "to_position": 3, "elapsed_days": 2.0, "change": 4.0, "change_per_day": 2.0,
        })
        self.assertIsNone(snapshot["measured_growth"]["stem_diameter_mm"])
        self.assertEqual(snapshot["predictive_status"], "insufficient_data")
        self.assertEqual(self.rpc.await_args.args[1]["p_as_of"], "2026-12-03T08:00:00+00:00")

    async def test_observation_validation_and_authenticated_actor(self):
        payload = {
            "operation_id": OPERATION, "metric": "height_cm", "value": 21,
            "method": " ruler ", "observed_at": AS_OF,
        }
        self.rpc.return_value = [observation(1, AS_OF, 21)]
        result = await self.client.post(f"{PATH}/observations", json=payload)
        self.assertEqual(result.status_code, 200, result.text)
        sent = self.rpc.await_args.args[1]
        self.assertEqual(sent["p_actor"], ACTOR)
        self.assertEqual(sent["p_operation"], OPERATION)
        self.assertEqual(sent["p_method"], "ruler")
        invalid_inputs = (
            {"value": -5}, {"actor_id": SOURCE}, {"metric": "inspection"},
            {"observed_at": "2026-12-03T08:00:00"},
        )
        for invalid in invalid_inputs:
            result = await self.client.post(f"{PATH}/observations", json={**payload, **invalid})
            self.assertEqual(result.status_code, 422)
        self.assertEqual(self.rpc.await_count, 1)

    async def test_lineage_pagination_and_verification_status(self):
        link = {
            "operation_id": OPERATION, "source_plant_id": SOURCE, "relationship": "mother",
            "evidence": "Register entry 9", "position": 2, "nursery_id": NURSERY,
            "plant_id": PLANT, "actor_id": ACTOR, "recorded_at": AS_OF,
        }
        self.rpc.return_value = [link]
        write = {key: link[key] for key in ("operation_id", "source_plant_id", "relationship", "evidence")}
        response = await self.client.post(f"{PATH}/lineage", json=write)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["verification_status"], "unverified")
        self.assertEqual(self.rpc.await_args.args[1]["p_source"], SOURCE)
        self.rpc.return_value = [link, {**link, "position": 1}]
        response = await self.client.get(f"{PATH}/lineage", params={"direction": "descendants", "limit": 1})
        self.assertEqual(response.json()["next_before_position"], 2)
        self.assertEqual(self.rpc.await_args.args[1]["p_direction"], "descendants")

    async def test_scouting_flags_are_evidence_based_and_tenant_scope_is_enforced(self):
        queue = f"/api/nurseries/{NURSERY}/scouting/queue"
        self.rpc.return_value = [
            {"plant_id": PLANT, "last_inspected_at": None, "observation_position": None},
            {"plant_id": SOURCE, "last_inspected_at": AS_OF, "observation_position": 4},
        ]
        self.role = "viewer"
        response = await self.client.post(queue, json={"plant_ids": [PLANT, SOURCE]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["priority_reason"] for row in response.json()],
                         ["no_recorded_inspection", "oldest_recorded_inspection"])
        denied = await self.client.post(f"{PATH}/observations", json={
            "operation_id": OPERATION, "metric": "inspection", "method": "field visit",
            "observed_at": AS_OF, "notes": "Inspected",
        })
        self.assertEqual(denied.status_code, 403)
        self.nursery = str(uuid4())
        denied = await self.client.post(queue, json={"plant_ids": [PLANT]})
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(self.rpc.await_count, 1)
