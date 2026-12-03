"""Classify a validated plant image or report an abstention."""

import logging
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from models.disease_vision.inference import vision_service
from security.file_scanner import validate_image_upload

router = APIRouter(prefix="/api/ai/vision", tags=["Computer Vision"])
logger = logging.getLogger(__name__)


@router.post("/disease")
async def analyze_plant_disease_image(
    file: UploadFile = File(...),
    nursery_id: Optional[str] = Query(None),
    crop: Optional[str] = Query(None, min_length=1, max_length=80),
) -> dict:
    valid, reason = await validate_image_upload(file)
    if not valid:
        raise HTTPException(400, reason)

    try:
        file_bytes = await file.read()
        result = await run_in_threadpool(vision_service.predict, file_bytes, nursery_id, crop)
    except Exception as exc:
        logger.exception("Plant image inference failed")
        raise HTTPException(503, "Plant image classifier unavailable") from exc

    if result["diagnostic_status"] == "abstained":
        return {"status": "abstained", "message": "No image classification available.", "data": result}
    return {"status": "success", "message": "Image classification candidate available.", "data": result}
