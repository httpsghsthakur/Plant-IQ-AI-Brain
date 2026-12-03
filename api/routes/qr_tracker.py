import json
import os
import re
import threading
from datetime import datetime
from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import qrcode

from api.dependencies import CurrentUser, require_permission

router = APIRouter(prefix="/api/qr", tags=["QR Tracker"])

# Directories and Persistence
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DB_FILE = os.path.join(BASE_DIR, "plants.json")
QR_DIR = os.path.join(BASE_DIR, "qr_codes")
_DB_LOCK = threading.Lock()
_SAFE_PLANT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

os.makedirs(QR_DIR, exist_ok=True)

# Initialize JSON DB if missing
if not os.path.exists(DB_FILE):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump({}, f)

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


def _validate_plant_id(plant_id: str) -> str:
    if not _SAFE_PLANT_ID.match(plant_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid plant_id. Use 1-64 alphanumeric, hyphen, or underscore characters.",
        )
    return plant_id


def load_db():
    with _DB_LOCK:
        with open(DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)


def save_db(data):
    with _DB_LOCK:
        tmp_path = f"{DB_FILE}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp_path, DB_FILE)


@router.post("/create-plant/{plant_id}")
async def create_plant(
    request: Request,
    plant_id: str,
    user: CurrentUser = Depends(require_permission("qr:generate")),
):
    """Generate a QR code and corresponding plant tracker payload."""
    plant_id = _validate_plant_id(plant_id)
    db = load_db()

    if plant_id in db:
        return {"status": "error", "message": "Plant ID already exists"}

    db[plant_id] = {
        "plant_id": plant_id,
        "nursery_id": user.nursery_id,
        "created_by": user.id,
        "status": "Healthy",
        "created_at": datetime.now().strftime("%d %b %Y %I:%M %p"),
        "actions": [],
    }
    save_db(db)

    if "onrender.com" in str(request.base_url) or "localhost" in str(request.base_url):
        base = "https://plantiq.ktwr.in"
    else:
        base = str(request.base_url).rstrip("/")

    plant_url = f"{base}/plant/{plant_id}"

    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(plant_url)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white")
    qr_path = os.path.join(QR_DIR, f"{plant_id}.png")
    img.save(qr_path)

    backend_base = str(request.base_url).rstrip("/")
    return {
        "status": "success",
        "message": "Plant created successfully",
        "plant_url": plant_url,
        "qr_image_url": f"{backend_base}/static_qr/{plant_id}.png",
    }


@router.post("/add-action/{plant_id}")
async def add_action(
    plant_id: str,
    payload: dict = Body(...),
    user: CurrentUser = Depends(require_permission("plants:write")),
):
    """Append a new action to the plant's history log."""
    plant_id = _validate_plant_id(plant_id)
    db = load_db()
    if plant_id not in db:
        raise HTTPException(status_code=404, detail="Plant not found")

    plant_nursery = db[plant_id].get("nursery_id")
    if plant_nursery and user.nursery_id and plant_nursery != user.nursery_id and user.role not in {"super_admin", "platform_admin"}:
        raise HTTPException(status_code=403, detail="Access denied: nursery isolation violation")

    action_name = payload.get("action")
    if not action_name or not isinstance(action_name, str):
        raise HTTPException(status_code=400, detail="Action is required")

    action = {
        "name": action_name.strip(),
        "actor_id": user.id,
        "timestamp": datetime.now().strftime("%d %b %I:%M %p"),
    }
    db[plant_id]["actions"].append(action)
    save_db(db)

    return {"status": "success", "message": f"Action '{action_name}' added."}


@router.get("/plant/{plant_id}", response_class=HTMLResponse)
async def view_plant_page(request: Request, plant_id: str):
    """Dynamic standalone HTML viewer accessed instantly when QR code is scanned."""
    plant_id = _validate_plant_id(plant_id)
    db = load_db()
    plant = db.get(plant_id)

    if not plant:
        return templates.TemplateResponse("plant_error.html", {"request": request, "plant_id": plant_id})

    return templates.TemplateResponse(
        "plant_qr.html",
        {"request": request, "plant": plant},
    )
