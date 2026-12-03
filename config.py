"""
PlantIQ AI Brain — Global Configuration
Enterprise Security Architecture
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Environment ─────────────────────────────────────────────────────────
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT == "production"
IS_DEVELOPMENT = ENVIRONMENT == "development"
DEBUG = not IS_PRODUCTION

# ─── Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "generated"
MODELS_DIR = BASE_DIR / "trained_models"
GENERATORS_DIR = BASE_DIR / "data" / "generators"

# ─── Supabase Configuration ──────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")  # Anon key (public, RLS-enforced)
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")  # Server-side admin key
VISION_MODEL_DIR = os.getenv("PLANTIQ_VISION_MODEL_DIR", "")

# ─── JWT / Authentication ────────────────────────────────────────────────
JWT_ALGORITHM = "RS256"  # Supabase uses RS256
JWKS_URL = f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json" if SUPABASE_URL else ""
JWKS_CACHE_TTL = 3600  # Cache JWKS for 1 hour
JWT_AUDIENCE = "authenticated"  # Supabase default audience
JWT_ISSUER = f"{SUPABASE_URL}/auth/v1" if SUPABASE_URL else ""
TOKEN_EXPIRY_MINUTES = 60
REFRESH_TOKEN_EXPIRY_DAYS = 30

# ─── Encryption ──────────────────────────────────────────────────────────
ENCRYPTION_MASTER_KEY = os.getenv("ENCRYPTION_MASTER_KEY", "")
HMAC_SECRET = os.getenv("HMAC_SECRET", "")

# ─── CORS ────────────────────────────────────────────────────────────────
_default_origins = "http://localhost:3000,http://localhost:5173,http://localhost:8080"
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS if o.strip()]

# ─── Rate Limiting ───────────────────────────────────────────────────────
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
RATE_LIMIT_GLOBAL = os.getenv("RATE_LIMIT_GLOBAL", "100/minute")
RATE_LIMIT_AUTH = os.getenv("RATE_LIMIT_AUTH", "10/minute")
RATE_LIMIT_AI_INFERENCE = os.getenv("RATE_LIMIT_AI", "30/minute")
RATE_LIMIT_CHAT = os.getenv("RATE_LIMIT_CHAT", "15/minute")
RATE_LIMIT_UPLOAD = os.getenv("RATE_LIMIT_UPLOAD", "10/minute")

# ─── Redis (optional for dev, required for prod) ────────────────────────
REDIS_URL = os.getenv("REDIS_URL", "")
REDIS_ENABLED = bool(REDIS_URL)

# ─── File Upload Limits ─────────────────────────────────────────────────
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 50

# ─── Request Security ───────────────────────────────────────────────────
MAX_REQUEST_BODY_SIZE = 10 * 1024 * 1024  # 10 MB default
REPLAY_WINDOW_SECONDS = 300  # 5 min window for replay attack prevention
REQUEST_ID_HEADER = "X-Request-ID"

# ─── Threat Detection ───────────────────────────────────────────────────
BRUTE_FORCE_MAX_ATTEMPTS = 5
BRUTE_FORCE_WINDOW_MINUTES = 15
BRUTE_FORCE_LOCKOUT_MINUTES = 30
SUSPICIOUS_REQUEST_THRESHOLD = 50  # requests per minute from single IP

# ─── Audit Logging ──────────────────────────────────────────────────────
AUDIT_ENABLED = os.getenv("AUDIT_ENABLED", "true").lower() == "true"
AUDIT_LOG_TABLE = "audit_logs"

# ─── Nursery Configuration ──────────────────────────────────────────────
NURSERY_NAME = "Green Valley Walnut Nursery"
NURSERY_LOCATION = "Kashmir, India"
CURRENCY = "₹"

# ─── Data Generation Parameters ─────────────────────────────────────────
NUM_WORKERS = 15
NUM_PLANTS = 5000
NUM_ZONES = 6
NUM_SENSORS = 20
HISTORY_DAYS = 365

ZONES = [
    {"id": "ZONE-A", "name": "Greenhouse A", "type": "greenhouse", "capacity": 1000},
    {"id": "ZONE-B", "name": "Greenhouse B", "type": "greenhouse", "capacity": 1000},
    {"id": "ZONE-C", "name": "Open Field C", "type": "open_field", "capacity": 1200},
    {"id": "ZONE-D", "name": "Open Field D", "type": "open_field", "capacity": 1000},
    {"id": "ZONE-E", "name": "Nursery Beds E", "type": "nursery_bed", "capacity": 500},
    {"id": "ZONE-F", "name": "Hardening Zone F", "type": "hardening", "capacity": 300},
]

PLANT_VARIETIES = [
    {"name": "Kashmiri Walnut", "code": "KW", "price_range": (2500, 3500), "growth_rate": 0.3},
    {"name": "Chandler", "code": "CH", "price_range": (2000, 3000), "growth_rate": 0.35},
    {"name": "Franquette", "code": "FR", "price_range": (1800, 2800), "growth_rate": 0.28},
    {"name": "Local Variety", "code": "LV", "price_range": (1200, 2000), "growth_rate": 0.25},
    {"name": "Pusa Kanchan", "code": "PK", "price_range": (2200, 3200), "growth_rate": 0.32},
]

GRAFT_METHODS = ["whip_and_tongue", "bud_grafting", "cleft_grafting", "bark_grafting", "side_veneer"]

# ─── Optimal Environmental Ranges ───────────────────────────────────────
OPTIMAL_CONDITIONS = {
    "temperature": {"min": 18, "max": 28, "critical_low": 5, "critical_high": 38},
    "humidity": {"min": 55, "max": 75, "critical_low": 30, "critical_high": 90},
    "soil_moisture": {"min": 40, "max": 60, "critical_low": 25, "critical_high": 80},
    "light_intensity": {"min": 15000, "max": 45000, "unit": "lux"},
    "soil_ph": {"min": 6.0, "max": 7.5, "optimal": 6.8},
}

# ─── Worker Scoring Weights ─────────────────────────────────────────────
WORKER_SCORE_WEIGHTS = {
    "attendance": 0.25,
    "productivity": 0.30,
    "quality": 0.30,
    "initiative": 0.15,
}

# ─── Disease Risk Factors ───────────────────────────────────────────────
DISEASES = [
    {"name": "Walnut Blight", "risk_temp": (18, 24), "risk_humidity": 70, "severity": "high"},
    {"name": "Crown Rot", "risk_temp": (15, 25), "risk_humidity": 80, "severity": "high"},
    {"name": "Anthracnose", "risk_temp": (20, 28), "risk_humidity": 75, "severity": "medium"},
    {"name": "Powdery Mildew", "risk_temp": (15, 30), "risk_humidity": 60, "severity": "medium"},
    {"name": "Root Rot", "risk_temp": (10, 30), "risk_humidity": 85, "severity": "high"},
]

# ─── Financial Defaults ─────────────────────────────────────────────────
MONTHLY_LABOR_COST = 125000
MONTHLY_MATERIAL_COST = 85000
MONTHLY_UTILITY_COST = 18000
AVG_PLANT_PRICE = 2500
TARGET_PROFIT_MARGIN = 0.35

# ─── Model Training Parameters ──────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100
MAX_DEPTH = 8

# ─── TensorFlow CNN Training Parameters ─────────────────────────────
TF_IMAGE_SIZE = 224
TF_BATCH_SIZE = 32
TF_EPOCHS_PHASE1 = 10
TF_EPOCHS_PHASE2 = 25
TF_LEARNING_RATE_PHASE1 = 1e-3
TF_LEARNING_RATE_PHASE2 = 1e-5
TF_NUM_CLASSES = 37
TF_CROP_TYPES = 12
TF_BACKBONE = "EfficientNetB0"

# ─── API Configuration ──────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = int(os.environ.get("PORT", 8000))
API_VERSION = "v1"
API_TITLE = "PlantIQ AI Brain"
API_DESCRIPTION = "Intelligent Nursery Management System - AI/ML Backend"
