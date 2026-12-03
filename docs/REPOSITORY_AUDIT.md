# Phase 0 repository audit

Baseline commit `dc0725add03beb793ccb3220bdf31f63ce1006ee` on `main`. The inventory covers application code, tracked data and model artifacts, database migrations, frontend fragments, and deployment configuration. Review of the hosted Supabase schema, deployment, and physical devices requires access to those environments.

| Area | Baseline evidence |
| --- | --- |
| Backend | `main.py` registers FastAPI route modules under `api/routes`. Service singletons bind Supabase-backed analytics, trained models, rules, reports, and chat. Dashboard handlers also calculate several values directly. |
| Frontend | `frontend/src` contains React dashboard, advisor, and plant tracker components. There is no HTML entry point, build script, or supplied frontend Supabase module. The tracker is disconnected from `App.jsx`. |
| Data | `services/data_service.py` consumes existing plants, varieties, zones, IoT, diseases, grafts, attendance, tasks, orders and inventory. `001_security_tables.sql` supplies security DDL but assumes existing tables. QR tracking uses a separate local JSON file. |
| Security | Middleware, application roles, auditing and upload helpers exist. Baseline token verification and nursery scoping contain fail-open behavior. Existing direct database grants and hosted RLS remain unverified. |
| ML | `models`, `training`, `ml`, and `trained_models` contain model code, training utilities, bundled artifacts, and monitoring helpers. Generated CSVs and heuristic fallbacks are present. Local walnut validity and deployed artifact provenance remain unverified. |
| IoT | Reads persisted telemetry through Supabase. No device protocol adapter, secure command transport, simulator, or command acknowledgement surface was found. |
| Deployment | Python 3.11 container and a separate Nginx/systemd/Gunicorn VPS path. The checkout has no CI workflow or versioned example environment file. |
| Tests | No tracked application suite at baseline. Initial Python import and discovery failed in the system interpreter because FastAPI and httpx were absent. The frontend test script intentionally exits with an error. |

See the [feature inventory](CURRENT_FEATURE_INVENTORY.md), [architecture assessment](ARCHITECTURE_ASSESSMENT.md), and [technical debt](TECHNICAL_DEBT.md) for findings. The [roadmap](PLANTIQ_2_ROADMAP.md) and [implementation matrix](FEATURE_IMPLEMENTATION_MATRIX.md) define the milestone gates.
