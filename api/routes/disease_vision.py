from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from api.dependencies import AuthenticatedNurseryRequest, get_user, CurrentUser, require_permission, auth_rate_limit, chat_rate_limit, upload_rate_limit
from fastapi import Depends

from typing import Dict, Any, Optional
from models.disease_vision.inference import vision_service

router = APIRouter(prefix="/api/ai/vision", tags=["Computer Vision"])

@router.post("/disease")
async def analyze_plant_disease_image(
    file: UploadFile = File(...),
    nursery_id: Optional[str] = Query(None)
) -> Dict[str, Any]:
    """
    Accepts an Image Upload (PNG/JPG) of a plant leaf and uses a PyTorch Convolutional Neural Network (CNN)
    to classify whether the leaf is Healthy or has a disease (e.g. Walnut Blight, Crown Rot).
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        # Read the raw byte stream from the uploaded file
        file_bytes = await file.read()
        
        # Pass to the inference engine (respecting nursery-specific requirements)
        result = vision_service.predict(file_bytes, nursery_id=nursery_id)
        
        return {
            "status": "success",
            "message": "Image analyzed successfully using CNN.",
            "data": result
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CNN Processing Error: {str(e)}")
