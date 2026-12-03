# Baseline feature inventory

| Feature | Classification | Evidence and extent |
| --- | --- | --- |
| HTTP health response | Fully implemented | `api/routes/health.py` exposes basic liveness. Dependency readiness is separate. |
| Authentication, RBAC, tenancy | Implemented but defective | `security/jwt_validator.py`, `security/tenant_isolation.py`, `security/rbac.py`. The baseline accepted unchecked token claims and could grant access without a nursery assignment. |
| Audit, threat monitoring, rate limits | Partially implemented | `security/audit.py`, `security/threat_detector.py`, `security/rate_limiter.py`. Profile schema and multi-worker enforcement need validation. |
| Plant, zone, and graft data reads | Partially implemented | `services/data_service.py` maps existing Supabase rows into analytics frames. Application-owned schema, history, and genealogy are absent. |
| QR label and scan history | Requires architectural improvement | `api/routes/qr_tracker.py` and `templates` use a local file and generated images, separate from authenticated plant records. |
| NFC identity, ownership transfer, plant passport | Missing | No registration, revocation, or transfer workflow in the checkout. |
| Plant growth, stress, mortality | Partially implemented | `api/routes/plant_health.py` and `models/plant_health`; growth history is synthesized for existing live records. |
| Individual digital twin and lifecycle history | Missing | The dashboard digital twin route contains nursery aggregates. |
| Nursery dashboard, advisory chat, tracker | Implemented but defective | React fragments lack a runnable shell. Advisor rules use a placeholder score. The tracker uses a mock role and imports a missing module. |
| Dashboard climate, finance, and yield projections | Mock implementation | `api/routes/dashboard.py` contains explicit placeholders and plant-count-based projections. Separate model routes also exist. |
| Environmental, grafting, workforce, anomaly, financial, resource and yield analytics | Partially implemented | Dedicated `api/routes` and `models` packages. Production input fidelity and independent validation are unverified. |
| Image disease classification | Partially implemented | TensorFlow artifacts and a randomized heuristic fallback exist. Unknown-class handling and external crop validation are unverified. |
| Alerts and daily reports | Partially implemented | `services/alert_service.py`, `services/report_service.py`, and routes. Delivery and acknowledgement workflows are absent. |
| Model registry, drift and inference tracking | Partially implemented | `ml` and dashboard observability route. There is no verified release approval or production monitoring pipeline. |
| Field sync, device control, interventions, scouting, experiments, simulation, cross-nursery learning | Planned but not implemented | PlantIQ 2.0 requirements. Existing analytics and tasks supply limited inputs. |
