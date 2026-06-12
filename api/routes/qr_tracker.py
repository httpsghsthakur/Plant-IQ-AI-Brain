import json
import os
import qrcode
from datetime import datetime
from fastapi import APIRouter, HTTPException, Request, Body
from api.dependencies import AuthenticatedNurseryRequest, get_user, CurrentUser, require_permission, auth_rate_limit, chat_rate_limit, upload_rate_limit
from fastapi import Depends

from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

router = APIRouter(prefix="/api/qr", tags=["QR Tracker"])

# Directories and Persistence
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DB_FILE = os.path.join(BASE_DIR, "plants.json")
QR_DIR = os.path.join(BASE_DIR, "qr_codes")

os.makedirs(QR_DIR, exist_ok=True)

# Initialize JSON DB if missing
if not os.path.exists(DB_FILE):
    with open(DB_FILE, "w") as f:
        json.dump({}, f)

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


def load_db():
    with open(DB_FILE, "r") as f:
        return json.load(f)


def save_db(data):
    with open(DB_FILE, "w") as f:
        json.dump(data, f, indent=4)


@router.post("/create-plant/{plant_id}")
async def create_plant(request: Request, plant_id: str):
    """Generate a QR code and corresponding plant tracker payload."""
    db = load_db()
    
    if plant_id in db:
        return {"status": "error", "message": "Plant ID already exists"}
        
    db[plant_id] = {
        "plant_id": plant_id,
        "status": "Healthy",
        "created_at": datetime.now().strftime("%d %b %Y %I:%M %p"),
        "actions": []
    }
    save_db(db)
    
    # In production, ensure the QR embedded URL matches your live web domain instead of localhost
    if "onrender.com" in str(request.base_url) or "localhost" in str(request.base_url):
        # Provide the option to point directly to your frontend domain
        base = "https://plantiq.ktwr.in"
    else:
        base = str(request.base_url).rstrip("/")
        
    plant_url = f"{base}/plant/{plant_id}"
    
    # Generate QR Code
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(plant_url)
    qr.make(fit=True)
    
    # Save Image
    img = qr.make_image(fill_color="black", back_color="white")
    qr_path = os.path.join(QR_DIR, f"{plant_id}.png")
    img.save(qr_path)
    
    # Send backend API routes back to React so it can display the image natively
    backend_base = str(request.base_url).rstrip("/")
    return {
        "status": "success",
        "message": "Plant created successfully",
        "plant_url": plant_url,
        "qr_image_url": f"{backend_base}/static_qr/{plant_id}.png"
    }


@router.post("/add-action/{plant_id}")
async def add_action(plant_id: str, payload: dict = Body(...)):
    """Append a new action to the plant's history log."""
    db = load_db()
    if plant_id not in db:
        raise HTTPException(status_code=404, detail="Plant not found")
        
    action_name = payload.get("action")
    if not action_name:
        raise HTTPException(status_code=400, detail="Action is required")
        
    action = {
        "name": action_name,
        "timestamp": datetime.now().strftime("%d %b %I:%M %p")
    }
    db[plant_id]["actions"].append(action)
    save_db(db)
    
    return {"status": "success", "message": f"Action '{action_name}' added."}


@router.get("/plant/{plant_id}", response_class=HTMLResponse)
async def view_plant_page(request: Request, plant_id: str):
    """Dynamic standalone HTML viewer accessed instantly when QR code is scanned."""
    db = load_db()
    plant = db.get(plant_id)
    
    if not plant:
        return templates.TemplateResponse("plant_error.html", {"request": request, "plant_id": plant_id})
        
    return templates.TemplateResponse("plant_qr.html", {
        "request": request,
        "plant": plant
    })
