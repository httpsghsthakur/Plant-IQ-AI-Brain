# PlantIQ AI Brain

**Full-stack biological intelligence, multi-tenant operational traceability, and 100% locally owned ML inference for commercial nurseries.**

PlantIQ connects a **React 19 + TypeScript** nursery management UI to a **FastAPI** intelligence backend, **PostgreSQL** transactional state, and **project-trained local ML models**. It tracks every plant from propagation (mother plant, rootstock, scion) through field observations, lifecycle transitions, IoT telemetry, workforce operations, and scouting—without relying on third-party LLM APIs or external pretrained model weights.

[Highlights](#engineering-highlights) · [Architecture](#architecture) · [Workflow](#see-it-in-action) · [Quick Start](#quick-start) · [Verification](#verify-the-implementation) · [API Reference](docs/API_REFERENCE.md)

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase-4169E1?logo=postgresql&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Local%20CNN-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)

---

## Engineering Highlights

- **100% Local & Self-Owned AI/ML Pipeline:** Runs 8 local analytics models (`scikit-learn` / `XGBoost` / `IsolationForest`) plus a from-scratch TensorFlow `EfficientNetB0` image classifier (`weights=None`) and a local rule/ML advisor. No OpenAI, Gemini, hosted LLM fallbacks, or third-party pretrained weights.
- **Cryptographic Model Provenance & Safe Abstention:** Image inference loads only explicitly configured PlantIQ bundles (`PLANTIQ_VISION_MODEL_DIR`) verified against SHA-256 checksums (`plantiq.from_scratch.v1`), and abstains on missing models, invalid shapes, unsupported crops, or crop mismatches.
- **Transactional Plant Traceability in PostgreSQL:** Append-only lifecycle events and biological observations use `SECURITY DEFINER` RPCs with row-level locking (`FOR UPDATE`), optimistic concurrency (`previous_position`), idempotent retries (`operation_id`), and recursive-CTE cycle detection for propagation lineage.
- **Multi-Tenant Security & Credential Isolation:** Validates Supabase JWTs via Auth API, derives RBAC permissions from server-side profiles, enforces nursery boundaries across API and database layers, isolates per-request PostgREST tokens, and validates uploaded images by extension, size, magic bytes, and PIL integrity.
- **Full-Stack Integration:** Ships both the Python backend (`api/`, `models/`, `security/`, `services/`, `migrations/`) and the full React + TypeScript + Tailwind + Express/Vite frontend (`frontend/`) with role-based dashboards, digital twin views, scouting, and QR/NFC tracking.

---

## Architecture

```mermaid
flowchart LR
    UI["React 19 + TypeScript + Vite<br/>Admin, Worker & Customer Portals"] -->|"Bearer JWT + nursery_id"| API["FastAPI API Gateway<br/>RBAC, Rate Limits, Input & Upload Guards"]
    API --> Auth["Supabase Auth + Profile RBAC"]
    API --> Scope["Tenant Isolation & Scoped DataService"]
    Scope -->|"Isolated PostgREST client"| SupaRead[("Supabase Operational Tables<br/>Plants, IoT, Tasks, Orders, Inventory")]
    Scope --> ML["Local ML Engine (8/8 Models)<br/>Env, Health, Graft, Yield, Finance, Anomaly"]
    API --> Vision["Local TensorFlow CNN<br/>SHA-256 Verified Bundle + Abstention"]
    API -->|"Service-Role RPCs"| PG[("PostgreSQL Functions<br/>Lifecycle, Observations, Lineage, Scouting")]
```

### What Works Today

| Domain | Capabilities & Implementation |
| --- | --- |
| **Plant Lifecycle & Concurrency** | Append-only stage history against existing plant UUIDs with verified actor binding, idempotent `operation_id` retries, and `previous_position` conflict detection ([`lifecycle.py`](api/routes/lifecycle.py), [`002_plant_lifecycle.sql`](migrations/002_plant_lifecycle.sql)). |
| **Point-in-Time Digital Twin** | Reconstructs lifecycle and field observations (`height_cm`, `stem_diameter_mm`, `inspection`) at an `as_of` cutoff, computing measured growth rates while keeping missing data explicit ([`biological.py`](api/routes/biological.py), [`003_biological_intelligence.sql`](migrations/003_biological_intelligence.sql)). |
| **Propagation Traceability** | Records nursery-scoped `mother`, `rootstock`, and `scion` links with cycle detection, cross-nursery blocking, and cursor-paginated ancestry/descendant traversal. |
| **Evidence-Based Scouting** | Ranks batches of 1–100 plants by missing or oldest recorded inspection, returning supporting observation positions (benchmarked at **8–11 ms** on 100,000 plant IDs in isolated PostgreSQL). |
| **Local Disease Vision** | Validates image uploads (magic bytes, dimensions, PIL decode) and returns uncalibrated candidates from a local PlantIQ-trained bundle, or abstains safely ([`disease_vision.py`](api/routes/disease_vision.py), [`local_artifact.py`](models/disease_vision/local_artifact.py)). |
| **Nursery Analytics & Advisor** | Local models and unified dashboard endpoints for climate, irrigation optimization, disease risk, graft success, workforce burnout/workload, yield forecasting, pricing, financial P&L, anomaly detection, and local advisor chat ([`dashboard.py`](api/routes/dashboard.py), [`chat_service.py`](services/chat_service.py)). |
| **Full-Stack Frontend** | Multi-portal React + TypeScript UI covering Command Hero, Digital Twin Zone Map, Disease Intelligence, Autonomous Irrigation, Workforce & Financial views, Invoicing, QR/NFC plant logs, and Advisor Chat ([`frontend/`](frontend/)). |

---

## See It in Action

Consider tracking a newly grafted walnut sapling across field and dashboard workflows:

1. **Record Provenance:** Link the plant to its `scion` and `rootstock` plant UUIDs (`POST /api/nurseries/{nursery_id}/plants/{plant_id}/lineage`).
2. **Capture Lifecycle & Measurements:** Transition the plant to `graft_healing` with an `operation_id`, then log `height_cm` and `inspection` observations.
3. **Reconstruct Historical State:** Query `GET .../digital-twin?as_of=...` to view only observations recorded by that timestamp, along with observed growth velocity.
4. **Prioritize Field Scouting:** Submit candidate plant UUIDs to `POST .../scouting/queue`; uninspected plants surface first, followed by oldest recorded inspections.

Payload schemas and error contracts are documented in [API Reference](docs/API_REFERENCE.md).

---

## Repository Structure

```text
├── api/routes/          # FastAPI routers (lifecycle, biological, vision, dashboard, analytics, auth, admin)
├── security/            # JWT verification, RBAC permissions, tenant isolation, upload scanner, audit logging
├── services/            # Per-request scoped Supabase client, DataService transforms, Chat & Model services
├── models/              # 8 tabular ML models, Recommendation Engine, and local TensorFlow vision service
├── training/            # Local from-scratch TensorFlow CNN trainer, evaluator, and tabular training scripts
├── migrations/          # PostgreSQL DDL & SECURITY DEFINER RPCs (001 security, 002 lifecycle, 003 biological)
├── frontend/            # React 19 + TypeScript + Tailwind + Express/Vite full nursery application
├── tests/               # Python unit/integration tests and Node PGlite PostgreSQL migration suite
├── trained_models/      # Local serialized tabular model artifacts (.joblib)
└── docs/                # Architecture assessments, ADRs, testing strategy, roadmap & local training guide
```

---

## Quick Start

### Prerequisites
- **Python 3.11**
- **Node.js 18+** & `npm`

### 1. Clone & Configure Environment

```bash
git clone https://github.com/httpsghsthakur/Plant-IQ-AI-Brain.git
cd Plant-IQ-AI-Brain
```

Create a local `.env` in the repository root (and `frontend/.env.local` for the Vite UI):

| Variable | Location | Purpose |
| --- | --- | --- |
| `SUPABASE_URL` | `.env` | Existing Supabase project URL |
| `SUPABASE_KEY` | `.env` | Supabase public anon key |
| `SUPABASE_SERVICE_ROLE_KEY` | `.env` | Server-side key for profile lookups, audit logs, and protected RPCs |
| `PLANTIQ_VISION_MODEL_DIR` | `.env` | Optional path to a local verified PlantIQ image model bundle |
| `VITE_SUPABASE_URL` | `frontend/.env.local` | Supabase URL for frontend auth & queries |
| `VITE_SUPABASE_ANON_KEY` | `frontend/.env.local` | Supabase anon key for frontend client |

### 2. Start the FastAPI Backend (`http://localhost:8000`)

**Windows PowerShell:**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- OpenAPI Console: `http://localhost:8000/docs`
- Liveness & Models: `http://localhost:8000/api/health` and `http://localhost:8000/api/ai/models/status` (work even without Supabase credentials)

### 3. Start the React + TypeScript Frontend (`http://localhost:3000`)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. On `localhost`, the frontend automatically targets `http://localhost:8000/api` for all AI Brain endpoints.

---

## Verify the Implementation

### Backend & End-to-End API Pipeline Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
- Runs **24 automated tests** across in-process ASGI HTTP routes and mocked Supabase fixtures, covering JWT/RBAC/tenant isolation, lifecycle concurrency, biological twin/lineage/scouting, upload validation & bundle provenance, and full populated + empty-nursery analytics pipelines.

### Isolated PostgreSQL Migration & Performance Tests
```powershell
npm install --prefix .venv/pg-test --no-audit --no-fund @electric-sql/pglite@0.6.1
node tests/lifecycle_migration.mjs .venv/pg-test
```
- Verifies lifecycle transitions, idempotent writes, genealogy cycle rejection, `as_of` historical cutoffs, cursor pagination, nursery boundaries, role grants, and a **100-candidate scouting query over 100,000 plant IDs** in an isolated PGlite PostgreSQL runtime.

### Frontend Build Check
```bash
npm run --prefix frontend build
```

---

## Local Model Ownership & Training

PlantIQ trains and runs its own models locally. To train a new image classification bundle from random initialization on local crop splits (`train/`, `val/`, `test/`):

```bash
python training/train_tf_cnn.py --data_dir path/to/local-images --output_dir training_output/walnut-run
python training/evaluate_tf_cnn.py --data_dir path/to/local-images --model_dir training_output/walnut-run
```

Set `PLANTIQ_VISION_MODEL_DIR=training_output/walnut-run` and restart the API. Legacy ImageNet-derived checkpoints under `trained_models/disease_vision_tf/` lack PlantIQ from-scratch provenance and are rejected by inference. See [Local Model Training](docs/LOCAL_MODEL_TRAINING.md).

---

## Documentation & Engineering Tracker

- [API Reference](docs/API_REFERENCE.md) · [Database Architecture](docs/DATABASE_ARCHITECTURE.md) · [ADR 0001: Lifecycle History](docs/adr/0001-record-lifecycle-without-changing-legacy-stage.md)
- [Testing Strategy](docs/TESTING_STRATEGY.md) · [Implementation Status](docs/IMPLEMENTATION_STATUS.md) · [Feature Matrix](docs/FEATURE_IMPLEMENTATION_MATRIX.md)
- [Architecture Assessment](docs/ARCHITECTURE_ASSESSMENT.md) · [Roadmap](docs/PLANTIQ_2_ROADMAP.md) · [VPS Deployment Guide](deployment/vps/README.md)
