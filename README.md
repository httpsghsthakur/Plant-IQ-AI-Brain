# PlantIQ AI Brain

FastAPI backend for PlantIQ nursery analytics and operations. It uses Supabase Auth and PostgreSQL for live data, and provides model inference, reporting, and a legacy QR tracker.

## Run locally

Use Python 3.11 and install the pinned dependencies into a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

Set `SUPABASE_URL`, `SUPABASE_KEY` (the project public API key), and `SUPABASE_SERVICE_ROLE_KEY` (server only) for protected endpoints. Users need a provisioned `public.profiles` row. Nursery roles need a nursery assignment. The browser API console is at `/docs` in development.

The repository assumes an existing PlantIQ Supabase schema. Verify prerequisites and apply [the lifecycle migration](docs/DATABASE_ARCHITECTURE.md) in staging before enabling the [lifecycle API](docs/API_REFERENCE.md).

The React files under `frontend/src` are integration fragments. See the [repository audit](docs/REPOSITORY_AUDIT.md), [roadmap](docs/PLANTIQ_2_ROADMAP.md), and [verification commands](docs/TESTING_STRATEGY.md).
