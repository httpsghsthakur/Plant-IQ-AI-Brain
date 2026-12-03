# Implementation status

## Phase 0 repository audit

The baseline audit, feature inventory, architecture assessment, technical debt register, roadmap and requirement matrix are in `docs/`. The external database and deployment remained outside the checkout. See the [audit](REPOSITORY_AUDIT.md) for baseline findings.

## Phase 1 milestone 1 — authenticated plant lifecycle history

FastAPI now delegates access-token validation to Supabase Auth and grants application privileges from the server-read profile. Unassigned nursery users fail the tenant check. The lifecycle endpoints use the existing plant UUID, enforce existing plant permissions, and capture the authenticated actor. The additive PostgreSQL migration supplies ordered, append-only records, retry handling, and stale update detection. The OpenAPI console exposes the API for development use. The existing React tracker has no lifecycle integration.

The [architecture decision](adr/0001-record-lifecycle-without-changing-legacy-stage.md) records how the new event history coexists with the legacy stage field.

Files include `api/routes/lifecycle.py`, `migrations/002_plant_lifecycle.sql`, the existing auth and tenant modules, application registration, tests and documentation. No application dependencies were added. PGlite is an isolated migration test dependency.

Eight HTTP tests passed with Supabase responses mocked, and the isolated PostgreSQL migration suite passed against a fixture with the expected key types. The main FastAPI app exposed both lifecycle routes in OpenAPI and returned 200 from its health endpoint. The dependency consistency check passed. Live Supabase, crop model evaluation and production records remain outside this verification.

See the [API contract](API_REFERENCE.md), [database prerequisites](DATABASE_ARCHITECTURE.md), [verification instructions](TESTING_STRATEGY.md) and [implementation matrix](FEATURE_IMPLEMENTATION_MATRIX.md).

The next Phase 1 work is staging validation of the external schema, followed by canonical identity and hierarchy, lifecycle policies, field capture, and historical membership. Crop validation, real field datasets, and physical device verification belong to later milestones.

## Advanced intelligence

| Capability | Status and code | Remaining work |
| --- | --- | --- |
| Digital twin and biological evidence | API and migration implemented in `api/routes/biological.py` and `migrations/003_biological_intelligence.sql`. Captures field measurements and inspections and joins recorded lifecycle state at a historical cutoff. | Historical location membership, sensor exposure, field predictions, and application UI. |
| Plant genealogy | Nursery-scoped direct sources and descendants with cycle prevention, evidence, and idempotent writes. | Seed lots, batches, corrections, visual family trees, and adjusted outcome comparisons. |
| Scouting | Orders an explicit candidate list by missing or oldest inspection. Returns the observation supporting the ordering. | Representative sampling, risk and uncertainty signals, route optimization, feedback, and durable field queues. |
| Image diagnosis | Existing image route validates uploads, abstains without usable model output, and labels successful output as an uncalibrated image candidate. | Crop-specific field validation, multimodal evidence, calibration, OOD detection, and expert feedback. |
| Other expansion capabilities | Legacy prototypes remain where already present. | Predictive grafting, interventions and biosecurity workflows, simulations and grading, passports, agent scheduling, research, cross-nursery learning, and verified irrigation remain open. |

The [API reference](API_REFERENCE.md) describes the new inputs and limits. All 16 automated API and classifier-contract tests passed. The isolated database checks passed with both migrations and a 100,000-plant scouting fixture. FastAPI exposed the routes and passed its health check. On Windows, the NumPy 2.2.6 pin resolved the native TensorFlow test failure. The bundled classifier produced an image candidate on a generated smoke-test image, and all eight analytics models loaded. Hosted schema validation and nursery-field model evaluation remain pending.

## Project-trained image models

The current API requires an explicitly selected PlantIQ training bundle. The historical ImageNet-derived checkpoints have been disabled for inference. The local training pipeline emits file digests for the checkpoint and labels. A real walnut dataset and independent field evaluation are still needed. See [local model training](LOCAL_MODEL_TRAINING.md).
