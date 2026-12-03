"""Tenant-scoped lifecycle events for an existing plant."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from security.jwt_validator import CurrentUser
from security.rbac import require_permission
from security.tenant_isolation import verify_nursery_access
from services.plant_database import plant_rpc

router = APIRouter(
    prefix="/api/nurseries/{nursery_id}/plants/{plant_id}/lifecycle",
    tags=["Plant Lifecycle"],
)
read_plants = require_permission("plants:read")
write_plants = require_permission("plants:write")
Position = Annotated[int, Field(ge=1, le=2**63 - 1)]


class LifecycleChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: UUID
    previous_position: Position | None = None
    new_stage: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    evidence: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] | None = None


class LifecycleEvent(LifecycleChange):
    position: Position
    nursery_id: UUID
    plant_id: UUID
    actor_id: UUID
    previous_stage: str | None
    recorded_at: datetime
    verification_status: Literal["unverified"]


class LifecyclePage(BaseModel):
    events: list[LifecycleEvent]
    next_before_position: Position | None


@router.get("", response_model=LifecyclePage)
async def list_lifecycle(
    nursery_id: UUID,
    plant_id: UUID,
    user: Annotated[CurrentUser, Depends(read_plants)],
    before_position: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> LifecyclePage:
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("list_plant_lifecycle_events", {
        "p_nursery": str(nursery_id),
        "p_plant": str(plant_id),
        "p_before": before_position,
        "p_limit": limit + 1,
    }, conflict="Lifecycle conflict. Refresh history or retry the original operation.")
    return LifecyclePage(
        events=rows[:limit],
        next_before_position=rows[limit - 1]["position"] if len(rows) > limit else None,
    )


@router.post("", response_model=LifecycleEvent)
async def record_lifecycle(
    nursery_id: UUID,
    plant_id: UUID,
    change: LifecycleChange,
    user: Annotated[CurrentUser, Depends(write_plants)],
) -> LifecycleEvent:
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("record_plant_lifecycle_event", {
        "p_nursery": str(nursery_id),
        "p_plant": str(plant_id),
        "p_operation": str(change.operation_id),
        "p_actor": user.id,
        "p_previous_position": change.previous_position,
        "p_stage": change.new_stage,
        "p_reason": change.reason,
        "p_evidence": change.evidence,
    }, conflict="Lifecycle conflict. Refresh history or retry the original operation.")
    return LifecycleEvent.model_validate(rows[0])
