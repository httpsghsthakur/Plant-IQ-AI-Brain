# PlantIQ AI Brain

**Nursery intelligence built around the history of each plant.**

PlantIQ is a Python backend for commercial nurseries. It connects an existing plant ID to its lifecycle, measurements, inspections, and propagation sources so a team can answer practical questions. What changed after grafting? Where did the scion come from? Which plants should be inspected first?

[See it in action](#see-it-in-action) · [Architecture](#architecture) · [Quick start](#quick-start) · [API reference](docs/API_REFERENCE.md) · [Roadmap](docs/PLANTIQ_2_ROADMAP.md)

`Python 3.11` · `FastAPI` · `Supabase Auth` · `PostgreSQL` · `TensorFlow` · `scikit-learn`

## What works today

| Capability | What it does |
| --- | --- |
| **Plant lifecycle** | Records stage changes against existing plant IDs. Writes identify the authenticated actor, support safe retries, and reject changes based on stale history. |
| **Digital twin** | Reconstructs lifecycle and observation history as of a chosen time. Shows measured growth from recorded height and stem diameter. Missing evidence remains visible. |
| **Propagation traceability** | Records mother plant, rootstock, and scion links with supporting evidence. The API returns direct sources and descendants and rejects cycles and cross-nursery links. |
| **Scouting** | Ranks a supplied shortlist by missing or oldest recorded inspection and points back to the supporting observation. |
| **Image classification** | Validates uploads and can return an uncalibrated image candidate from a configured PlantIQ-trained model. It abstains for an unavailable model, unsupported reported crop, or crop mismatch. |
| **Nursery analytics** | Existing endpoints cover environment, grafting, workforce, resources, forecasts, finance, and anomalies. Several rely on prototype models or heuristic inputs. |

## See it in action

Consider a grafted plant that needs a follow-up visit.

1. **Record its origin.** Link the plant to its scion and rootstock and attach a reference to the propagation register.
2. **Capture field evidence.** Record a lifecycle transition to `graft_healing`, then enter the plant's height and the measurement method.
3. **Reconstruct what was known.** Open the digital twin with an `as_of` timestamp. It uses only observations made and recorded by that time. With two measurements at distinct times, it shows the observed change and the records behind it.
4. **Plan the next round.** Submit a shortlist to the scouting queue. Plants without inspection records appear first, followed by those inspected least recently.

For the payloads and behavior behind this workflow, see the [API reference](docs/API_REFERENCE.md).

## Architecture

```mermaid
flowchart LR
    Client["Nursery client or OpenAPI console"] --> API["FastAPI"]
    API --> Auth["Supabase Auth<br/>Validates access tokens"]
    API --> Scope["Plant permissions and nursery scope"]
    Scope --> RPC["PostgreSQL functions<br/>Validate and record plant events"]
    RPC --> DB[("Existing plant IDs<br/>Lifecycle, observations, lineage")]
    RPC --> Twin["Digital twin and scouting"]
    API --> Vision["Image validation and TensorFlow classifier"]
```

The biological intelligence API keeps the host application's plant UUID and adds lifecycle and evidence records in PostgreSQL. Writes validate nursery ownership in the database. Transactions and uniqueness constraints make retries safe, and append-only history supports point-in-time reads. The image route runs independently of those operational records.

| In this repository | Purpose |
| --- | --- |
| [`api/routes/`](api/routes/) | HTTP contracts for operations, analytics, and image inference |
| [`security/`](security/) | Token validation, application roles, and nursery access checks |
| [`migrations/`](migrations/) | Lifecycle, observation, and lineage storage and database functions |
| [`models/`](models/) and [`trained_models/`](trained_models/) | Analytics code and bundled model artifacts |
| [`tests/`](tests/) | API, inference contract, and migration tests |

## Quick start

Use **Python 3.11**. Clone the repository and open it in a terminal.

```bash
git clone https://github.com/httpsghsthakur/Plant-IQ-AI-Brain.git
cd Plant-IQ-AI-Brain
```

**macOS and Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

Open the [OpenAPI console](http://localhost:8000/docs) or check [application liveness](http://localhost:8000/api/health). Both work without Supabase credentials.

### Connect an existing nursery database

1. Create a local `.env` file with the settings below. Keep the service-role key in the server environment.
2. Verify the existing Supabase tables and grants, then apply the migrations in order in staging. The migrations assume a host PlantIQ schema. See the [database prerequisites](docs/DATABASE_ARCHITECTURE.md).
3. Use a Supabase access token for a provisioned PlantIQ profile, and use plant and nursery UUIDs from that database. In the OpenAPI console, choose **Authorize** and enter the access token.

| Setting | Purpose |
| --- | --- |
| `SUPABASE_URL` | URL of the existing Supabase project |
| `SUPABASE_KEY` | Project public API key |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-side key for profile lookups and protected database functions |

## Verify the implementation

From the repository root, with the virtual environment active:

```bash
python -m unittest discover -s tests -v
```

With Node.js and npm, run the migrations against an isolated PostgreSQL fixture:

```bash
npm install --prefix .venv/pg-test --no-audit --no-fund @electric-sql/pglite@0.6.1
node tests/lifecycle_migration.mjs .venv/pg-test
```

Local checks exercise HTTP contracts, both operational migrations, and scouting with **100 candidates in a 100,000-plant fixture**. Hosted Supabase validation and nursery-field model evaluation remain open.

## Model ownership

PlantIQ runs project-trained models locally. The image training pipeline starts with random weights and reads a local dataset. Enable inference by configuring an evaluated PlantIQ bundle with `PLANTIQ_VISION_MODEL_DIR`. See [local model training](docs/LOCAL_MODEL_TRAINING.md).

## Project status

PlantIQ currently ships the operational backend and APIs. The React files in [`frontend/src`](frontend/src/) are integration components. Walnut image classification requires a project-trained model and field validation. Predictive digital twins, offline field workflows, and hardware integrations remain on the roadmap.

[Implementation tracker](docs/IMPLEMENTATION_STATUS.md) · [Architecture assessment](docs/ARCHITECTURE_ASSESSMENT.md) · [VPS deployment guide](deployment/vps/README.md)
