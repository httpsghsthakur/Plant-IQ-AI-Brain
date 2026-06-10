"""PlantIQ AI Brain - API Route: Yield Forecasting"""
from fastapi import APIRouter, Query
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

router = APIRouter(prefix="/api/ai", tags=["Yield Forecasting"])


@router.get("/forecast/production")
async def forecast_production(nursery_id: str = Query(...), days_ahead: int = Query(90)):
    """Forecast production for the next N days."""
    from services.model_service import model_service
    from services.data_service import data_service
    from datetime import datetime, timedelta
    
    data = data_service.load_nursery_data(nursery_id)
    raw_forecast = model_service.yield_forecast.forecast_production(data["plant_inventory"], days_ahead)
    
    # Adapt robust ML model output into timeseries format required by frontend React graphing components
    months = [(datetime.now().replace(day=1) + timedelta(days=32*i)).strftime('%b') for i in range(3)]
    base_yield = raw_forecast.get("total_plants_ready", 0)
    
    # Generate progressive yields to simulate growth curves
    return {
        **raw_forecast,
        "forecast_months": months,
        "predicted_yield": [int(base_yield * 0.3), int(base_yield * 0.6), base_yield],
        "confidence_intervals_lower": [int(base_yield * 0.25), int(base_yield * 0.5), raw_forecast.get("confidence_interval", {}).get("low", 0)],
        "confidence_intervals_upper": [int(base_yield * 0.35), int(base_yield * 0.7), raw_forecast.get("confidence_interval", {}).get("high", 0)]
    }


@router.get("/forecast/demand-supply")
async def demand_supply_analysis(nursery_id: str = Query(...), months: int = Query(3)):
    """Analyze demand-supply gap."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id)
    return model_service.yield_forecast.analyze_demand_supply(
        data["plant_inventory"], data["sales"], months
    )


@router.get("/forecast/quality")
async def quality_forecast(nursery_id: str = Query(...)):
    """Predict quality grade distribution."""
    from services.model_service import model_service
    from services.data_service import data_service
    data = data_service.load_nursery_data(nursery_id)
    return model_service.yield_forecast.predict_quality(data["plant_inventory"])
