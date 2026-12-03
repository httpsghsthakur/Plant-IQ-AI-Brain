"""Evidence-backed twin, lineage and scouting for existing PlantIQ plants."""

from math import isfinite
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from api.routes.lifecycle import LifecycleEvent, Position
from security.jwt_validator import CurrentUser
from security.rbac import require_permission
from security.tenant_isolation import verify_nursery_access
from services.plant_database import plant_rpc

router = APIRouter(prefix="/api/nurseries/{nursery_id}", tags=["Biological Intelligence"])
ReadPlants = Annotated[CurrentUser, Depends(require_permission("plants:read"))]
WritePlants = Annotated[CurrentUser, Depends(require_permission("plants:write"))]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Metric = Literal["height_cm", "stem_diameter_mm", "inspection"]
Relationship = Literal["mother", "scion", "rootstock"]
BiologicalNumber = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Uncertainty = Annotated[float, Field(ge=0, allow_inf_nan=False)]
OBSERVATION_CONFLICT = "An observation with this operation ID already has different evidence."
LINEAGE_CONFLICT = "Lineage conflict. Check the existing source, operation ID and ancestry."
HISTORY_LIMIT = 25


class ObservationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: UUID
    metric: Metric
    value: BiologicalNumber | None = None
    uncertainty: Uncertainty | None = None
    method: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    notes: Note | None = None
    observed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_evidence(self):
        if self.metric == "inspection":
            if self.value is not None or self.uncertainty is not None or self.notes is None:
                raise ValueError("Inspection records require notes and no measurement")
        elif self.value is None:
            raise ValueError("A measurement requires a positive value")
        return self


class Observation(ObservationInput):
    position: Position
    nursery_id: UUID
    plant_id: UUID
    actor_id: UUID
    recorded_at: AwareDatetime


class GrowthChange(BaseModel):
    from_position: Position
    to_position: Position
    elapsed_days: float
    change: float
    change_per_day: float | None


class EvidenceSeries(BaseModel):
    source: Literal["measurement", "human_observation"]
    records: list[Observation]
    truncated: bool


class TwinSnapshot(BaseModel):
    plant_id: UUID
    nursery_id: UUID
    as_of: AwareDatetime
    lifecycle: LifecycleEvent | None
    observations: dict[Metric, EvidenceSeries]
    measured_growth: dict[Metric, GrowthChange | None]
    predictive_status: Literal["insufficient_data"] = "insufficient_data"


class LineageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: UUID
    source_plant_id: UUID
    relationship: Relationship
    evidence: Note


class LineageLink(LineageInput):
    position: Position
    nursery_id: UUID
    plant_id: UUID
    actor_id: UUID
    recorded_at: AwareDatetime
    verification_status: Literal["unverified"] = "unverified"


class LineagePage(BaseModel):
    links: list[LineageLink]
    next_before_position: Position | None


class ScoutingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plant_ids: Annotated[list[UUID], Field(min_length=1, max_length=100)]


class ScoutingCandidate(BaseModel):
    plant_id: UUID
    last_inspected_at: AwareDatetime | None
    observation_position: Position | None
    priority_reason: Literal["no_recorded_inspection", "oldest_recorded_inspection"]


def measured_change(records: list[Observation]) -> GrowthChange | None:
    if not records:
        return None
    latest = records[0]
    for earlier in records[1:]:
        elapsed = (latest.observed_at - earlier.observed_at).total_seconds() / 86400
        if elapsed > 0 and latest.value is not None and earlier.value is not None:
            change = latest.value - earlier.value
            rate = change / elapsed
            return GrowthChange(
                from_position=earlier.position,
                to_position=latest.position,
                elapsed_days=elapsed,
                change=change,
                change_per_day=rate if isfinite(rate) else None,
            )
    return None


@router.post("/plants/{plant_id}/observations", response_model=Observation)
async def record_observation(nursery_id: UUID, plant_id: UUID, body: ObservationInput, user: WritePlants):
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("record_plant_observation", {
        "p_nursery": str(nursery_id), "p_plant": str(plant_id), "p_actor": user.id,
        "p_operation": str(body.operation_id), "p_metric": body.metric, "p_value": body.value,
        "p_uncertainty": body.uncertainty, "p_method": body.method, "p_notes": body.notes,
        "p_observed_at": body.observed_at.isoformat(),
    }, conflict=OBSERVATION_CONFLICT, invalid="Observation timestamp cannot be in the future.")
    return Observation.model_validate(rows[0])


@router.get("/plants/{plant_id}/digital-twin", response_model=TwinSnapshot)
async def read_twin(nursery_id: UUID, plant_id: UUID, user: ReadPlants, as_of: AwareDatetime | None = None):
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("read_plant_twin", {
        "p_nursery": str(nursery_id), "p_plant": str(plant_id),
        "p_as_of": as_of.isoformat() if as_of else None,
    }, conflict=OBSERVATION_CONFLICT)
    snapshot = rows[0]["snapshot"]
    observations = {
        metric: EvidenceSeries(
            source="human_observation" if metric == "inspection" else "measurement",
            records=records[:HISTORY_LIMIT],
            truncated=len(records) > HISTORY_LIMIT,
        )
        for metric, records in snapshot["observations"].items()
    }
    return TwinSnapshot(
        plant_id=plant_id, nursery_id=nursery_id, as_of=snapshot["as_of"],
        lifecycle=snapshot["lifecycle"], observations=observations,
        measured_growth={
            metric: measured_change(series.records)
            for metric, series in observations.items() if metric != "inspection"
        },
    )


@router.post("/plants/{plant_id}/lineage", response_model=LineageLink)
async def record_lineage(nursery_id: UUID, plant_id: UUID, body: LineageInput, user: WritePlants):
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("record_plant_lineage", {
        "p_nursery": str(nursery_id), "p_plant": str(plant_id), "p_actor": user.id,
        "p_source": str(body.source_plant_id), "p_operation": str(body.operation_id),
        "p_relationship": body.relationship, "p_evidence": body.evidence,
    }, conflict=LINEAGE_CONFLICT, not_found="Plant or source not found")
    return LineageLink.model_validate(rows[0])


@router.get("/plants/{plant_id}/lineage", response_model=LineagePage)
async def list_lineage(
    nursery_id: UUID, plant_id: UUID, user: ReadPlants,
    direction: Literal["sources", "descendants"] = "sources",
    before_position: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
):
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("list_plant_lineage", {
        "p_nursery": str(nursery_id), "p_plant": str(plant_id), "p_direction": direction,
        "p_before": before_position, "p_limit": limit + 1,
    }, conflict=LINEAGE_CONFLICT)
    return LineagePage(
        links=rows[:limit],
        next_before_position=rows[limit - 1]["position"] if len(rows) > limit else None,
    )


@router.post("/scouting/queue", response_model=list[ScoutingCandidate])
async def prioritize_scouting(nursery_id: UUID, body: ScoutingInput, user: ReadPlants):
    verify_nursery_access(str(nursery_id), user)
    rows = await plant_rpc("prioritize_plant_inspections", {
        "p_nursery": str(nursery_id), "p_plants": [str(plant) for plant in body.plant_ids],
    }, conflict=OBSERVATION_CONFLICT)
    return [
        ScoutingCandidate(
            **row,
            priority_reason="no_recorded_inspection" if row["last_inspected_at"] is None
            else "oldest_recorded_inspection",
        )
        for row in rows
    ]
