"""PlantIQ AI Brain - API Route: Financial Analytics"""
from fastapi import APIRouter, Query
from api.dependencies import AuthenticatedNurseryRequest, get_user, CurrentUser, require_permission, auth_rate_limit, chat_rate_limit, upload_rate_limit
from fastapi import Depends

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

router = APIRouter(prefix="/api/ai", tags=["Financial Analytics"])


@router.get("/analyze/financials")
async def profit_loss_report(ctx: AuthenticatedNurseryRequest = Depends(), months: int = Query(3)):
    nursery_id = ctx.nursery_id
    """Generate Profit & Loss report."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.financial.get_profit_loss(
        data["sales"], data["expense"], months
    )


@router.get("/forecast/cashflow")
async def cashflow_forecast(ctx: AuthenticatedNurseryRequest = Depends(), months_ahead: int = Query(3)):
    nursery_id = ctx.nursery_id
    """Forecast cash flow."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.financial.forecast_cashflow(
        data["sales"], data["expense"], months_ahead
    )


@router.get("/optimize/costs")
async def optimize_costs(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Identify cost optimization opportunities."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.financial.optimize_costs(data["expense"])


@router.get("/recommend/pricing")
async def recommend_pricing(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Generate dynamic pricing recommendations."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return {"recommendations": model_service.financial.recommend_pricing(
        data["sales"], data["plant_inventory"]
    )}
