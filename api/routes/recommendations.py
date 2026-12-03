"""PlantIQ AI Brain - API Route: Recommendations & Reports"""
from fastapi import APIRouter, Query
from api.dependencies import AuthenticatedNurseryRequest, get_user, CurrentUser, require_permission, auth_rate_limit, chat_rate_limit, upload_rate_limit
from fastapi import Depends

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

router = APIRouter(prefix="/api/ai", tags=["Recommendations"])


@router.get("/reports/daily")
async def daily_report(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Generate comprehensive daily AI advisor report."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.recommendation.generate_daily_report(
        sensor_df=data["sensor"],
        plant_df=data["plant_inventory"],
        growth_df=data["growth"],
        disease_df=data["disease"],
        graft_df=data["graft"],
        attendance_df=data["attendance"],
        task_df=data["task"],
        sales_df=data["sales"],
        expense_df=data["expense"],
        inventory_df=data["inventory"],
    )


@router.get("/reports/dashboard")
async def performance_dashboard(ctx: AuthenticatedNurseryRequest = Depends()):
    nursery_id = ctx.nursery_id
    """Get performance dashboard data."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id, token=ctx.token)
    return model_service.recommendation.get_performance_dashboard(
        sensor_df=data["sensor"],
        plant_df=data["plant_inventory"],
        attendance_df=data["attendance"],
        sales_df=data["sales"],
        expense_df=data["expense"],
        task_df=data["task"],
    )
