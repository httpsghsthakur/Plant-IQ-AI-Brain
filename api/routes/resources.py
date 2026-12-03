"""PlantIQ AI Brain - API Route: Resource Optimization"""
from fastapi import APIRouter, Query
from api.dependencies import AuthenticatedNurseryRequest, get_user, CurrentUser, require_permission, auth_rate_limit, chat_rate_limit, upload_rate_limit
from fastapi import Depends

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

router = APIRouter(prefix="/api/ai", tags=["Resource Optimization"])


@router.get("/optimize/water")
async def optimize_water(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Get water usage optimization per zone."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return {"zones": model_service.resource.optimize_water(
        data["sensor"], data["inventory"]
    )}


@router.get("/optimize/fertilizer")
async def optimize_fertilizer(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Get fertilizer plan per zone and plant stage."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return {"plans": model_service.resource.get_fertilizer_plan(data["plant_inventory"])}


@router.get("/predict/inventory")
async def predict_inventory(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Predict inventory levels and reorder alerts."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return {"forecasts": model_service.resource.predict_inventory(data["inventory"])}


@router.get("/optimize/resources/summary")
async def resource_summary(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Get overall resource optimization summary."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.resource.get_resource_summary(
        data["inventory"], data["sensor"], data["plant_inventory"]
    )
