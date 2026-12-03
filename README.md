<div align="center">

# 🌱 PlantIQ AI Brain

**Full-Stack Nursery Intelligence, Plant Digital Twins & Local ML Platform**

*Know the history, health, lineage, and yield of every sapling — powered by FastAPI, PostgreSQL, React 19, and 100% self-hosted ML.*

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React_19-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase_RLS-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-EfficientNetB0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Features](#-what-it-does) • [Architecture](#-architecture) • [API Taste](#-api-in-60-seconds) • [Run Locally](#-run-locally-in-60-seconds) • [Benchmarks & Tests](#-verified-tests--benchmarks)

</div>

---

Commercial nurseries run on thin margins: a missed fungal outbreak, a bad batch of grafts, or stale stock counts can wipe out a season. **PlantIQ** turns raw greenhouse sensors, worker logs, graft sheets, and plant photos into an end-to-end operational brain — **without sending nursery data to OpenAI, Gemini, or any external AI API**.

### By the Numbers
- **8 Local ML Models + Custom Vision CNN** — Climate, disease risk, graft success, yield, dynamic pricing, resource optimization, worker burnout, anomaly detection, and from-scratch leaf disease classification.
- **74 FastAPI Endpoints** — Multi-tenant REST API with JWT verification, RBAC permissions, rate limiting, and OpenAPI docs.
- **8–11 ms Scouting at Scale** — Benchmarked PostgreSQL lateral-join scouting query across **100,000 plant records**.
- **3 Role-Based Portals** — Full React 19 + TypeScript UI (`frontend/`) for **Nursery Admins**, **Field Workers** (QR/NFC plant scanning), and **Customers**.

---

## ✨ What It Does

<table>
<tr>
<td width="50%" valign="top">

### 🧬 Biological & Field Intelligence
- **Point-in-Time Digital Twins:** Reconstruct any plant's lifecycle stage, height, stem diameter, and growth velocity as of any historical timestamp (`?as_of=...`).
- **Propagation Lineage DAG:** Track `mother`, `rootstock`, and `scion` links with PostgreSQL recursive-CTE cycle prevention and cross-nursery isolation.
- **Optimistic Lifecycle Ledger:** Append-only stage history with row-level `FOR UPDATE` locking, `previous_position` conflict checks, and idempotent offline-safe retries (`operation_id`).
- **Priority Scouting Queue:** Ranks plants with missing or oldest field inspections first.

</td>
<td width="50%" valign="top">

### 🤖 100% Local AI & Nursery Command
- **Climate & Autonomous Irrigation:** Zone-level heat/frost alerts, VPD comfort scoring, and moisture-driven watering schedules.
- **Grafting & Workforce Analytics:** Predicts graft survival probability, recommends worker-method pairings, and flags overtime burnout risks.
- **Yield, Pricing & Anomaly Detection:** Forecasts 30/60/90-day ready stock, detects sensor spikes/stuck sensors, and models P&L and reorder risks.
- **Vision Lab & Local Advisor:** Validates uploads (magic bytes + PIL) and classifies plant leaves using locally trained, SHA-256-verified TensorFlow weights — abstaining safely if uncalibrated or mismatched.

</td>
</tr>
</table>

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Frontend ["React 19 + TypeScript + Vite (Port 3000)"]
        UI["Admin / Worker / Customer Portals<br/>Digital Twin Map • Vision Lab • QR Scanner • Advisor Chat"]
    end

    subgraph Backend ["FastAPI + Security Layer (Port 8000)"]
        GW["JWT Auth • Profile RBAC • Tenant Isolation<br/>Rate Limiter • Input & Upload Scanners"]
        DS["Scoped DataService<br/>Per-Request PostgREST Clients & Safe Transforms"]
        ML["8 Local ML Models + Local Advisor<br/>+ SHA-256 Verified TensorFlow CNN"]
    end

    subgraph Data ["Supabase Auth + PostgreSQL"]
        PG["SECURITY DEFINER RPCs<br/>Lifecycle • Observations • Lineage • Scouting"]
        DB[("Nursery Tables & RLS<br/>Plants, IoT, Grafts, Tasks, Orders")]
    end

    UI -->|"Bearer JWT + nursery_id"| GW
    GW --> DS --> DB
    DS --> ML
    GW -->|"Service-Role RPCs"| PG
```

### Engineering Decisions That Matter
- **Zero External AI Lock-in:** Every predictor runs locally inside the Python service. Image training (`training/train_tf_cnn.py`) initializes EfficientNetB0 from scratch (`weights=None`) and binds weights + labels with a SHA-256 manifest (`provenance.json`).
- **Concurrency-Safe Multi-Tenancy:** `DataService` creates isolated per-request Supabase PostgREST clients instead of mutating shared globals, and isolates cached DataFrames by `(nursery_id, token_scope)`.
- **Database-Enforced Invariants:** Lifecycle transitions, observation timestamps, and lineage cycle checks live inside PostgreSQL transactions—not just Python route handlers.

---

## ⚡ API in 60 Seconds

Record a field measurement and query the plant's digital twin at a point in time:

```bash
# 1. Log a field height observation (idempotent via operation_id)
curl -X POST "http://localhost:8000/api/nurseries/$NURSERY_ID/plants/$PLANT_ID/observations" \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "operation_id": "0e103ae1-33ab-4d02-bd84-54bc66b84cfb",
    "metric": "height_cm",
    "value": 48.5,
    "uncertainty": 0.4,
    "method": "caliper",
    "observed_at": "2026-12-03T08:00:00Z"
  }'

# 2. Reconstruct the Digital Twin with measured growth velocity
curl -H "Authorization: Bearer $ACCESS_TOKEN" \
  "http://localhost:8000/api/nurseries/$NURSERY_ID/plants/$PLANT_ID/digital-twin"
```

<details>
<summary>Sample Digital Twin Response (shows real measured growth & explicit missing-data state)</summary>

```json
{
  "plant_id": "a37353da-f124-485e-99f6-279d4b5d75d0",
  "as_of": "2026-12-03T08:00:00Z",
  "observations": {
    "height_cm": {
      "source": "measurement",
      "records": [{ "position": 3, "value": 48.5, "uncertainty": 0.4, "method": "caliper" }],
      "truncated": false
    }
  },
  "measured_growth": {
    "height_cm": { "from_position": 1, "to_position": 3, "elapsed_days": 2.0, "change": 4.0, "change_per_day": 2.0 },
    "stem_diameter_mm": null
  },
  "predictive_status": "insufficient_data"
}
```

</details>

---

## 🚀 Run Locally in 60 Seconds

### 1. Backend (FastAPI — Port `8000`)

```powershell
git clone https://github.com/httpsghsthakur/Plant-IQ-AI-Brain.git
cd Plant-IQ-AI-Brain

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
> **Swagger UI:** `http://localhost:8000/docs` • **Health:** `http://localhost:8000/api/health` (works even without Supabase keys).

### 2. Frontend (React 19 + Vite — Port `3000`)

```bash
cd frontend
npm install
npm run dev
```
> Open `http://localhost:3000` — automatically connects to `http://localhost:8000/api` on `localhost`.

<details>
<summary>Environment Variables (for Supabase Auth & Operational Storage)</summary>

- Root `.env`: `SUPABASE_URL`, `SUPABASE_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, optional `PLANTIQ_VISION_MODEL_DIR`
- `frontend/.env.local`: `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`

</details>

---

## 🧪 Verified Tests & Benchmarks

| Suite | Command | Verified Result |
| --- | --- | --- |
| **API, Security, Vision & Pipeline** | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` | **24 / 24 tests passing** (ASGI HTTP, RBAC, tenant isolation, populated & empty-nursery ML pipelines, bundle provenance) |
| **PostgreSQL Migrations & Scale** | `node tests/lifecycle_migration.mjs .venv/pg-test` | **Passed** in isolated PGlite — lifecycle locks, lineage DAG cycles, `as_of` cutoffs, **100-candidate scouting over 100k plants in 8–11 ms** |
| **Frontend Production Bundle** | `npm run --prefix frontend build` | **Built cleanly** with Vite 6 (`dist/`) |

---

## 📁 Project Map

- `api/routes/` — FastAPI endpoints (dashboard, lifecycle, biological twin/lineage/scouting, vision, analytics, auth, admin)
- `security/` — Supabase JWT validator, RBAC permissions, multi-tenant guards, image upload scanner, audit logger
- `services/` — Isolated Supabase client, schema-resilient `DataService`, local `ChatService`, `ModelService`
- `models/` & `trained_models/` — 8 local tabular models, Recommendation Engine, and TensorFlow vision inference
- `training/` — From-scratch local CNN trainer (`train_tf_cnn.py`), evaluator (`evaluate_tf_cnn.py`), tabular trainers
- `migrations/` — PostgreSQL DDL & RPCs (`001_security_tables.sql`, `002_plant_lifecycle.sql`, `003_biological_intelligence.sql`)
- `frontend/` — Full React 19 + TypeScript + Tailwind + Express/Vite application
- `docs/` — [API Reference](docs/API_REFERENCE.md) • [Database Architecture](docs/DATABASE_ARCHITECTURE.md) • [Local Model Training](docs/LOCAL_MODEL_TRAINING.md) • [Roadmap](docs/PLANTIQ_2_ROADMAP.md)
