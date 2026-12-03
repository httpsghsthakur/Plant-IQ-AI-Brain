# PlantIQ 2.0 implementation matrix

Status applies to the inspected checkout and verified changes. Section numbers refer to the master development brief.

| Sections | Requirement | Status and evidence |
| --- | --- | --- |
| 1–3, 38–42, 44 | Audit, product direction, milestones and assurance | Phase 0 evidence in [repository audit](REPOSITORY_AUDIT.md); phase gates in [roadmap](PLANTIQ_2_ROADMAP.md). |
| 4–7 | Hierarchy, digital twins, lifecycle and genealogy | Lifecycle history, recorded-evidence twin, and direct plant lineage APIs implemented. Batch hierarchy, verification workflow, crop rules, and predictive state remain open. See [implementation status](IMPLEMENTATION_STATUS.md). |
| 8 | Grafting intelligence | Prototype predictors and worker/batch analytics in `models/graft_prediction`; workflow and validation pending. |
| 9–10, 13 | Multimodal diagnostics, biosecurity and phenotyping | Image classifier validates uploads and can abstain. Multimodal evidence, calibration, field validation, and surveillance workflows remain open. |
| 11–12, 14–15 | Interventions, simulation, grading and passports | Pending. Legacy reporting and QR routes provide limited inputs. |
| 16–19 | AI advisor, scouting, task optimization and workers | Scouting supports an evidence-based inspection-recency queue. Advisor rules and workforce models are prototypes. Field and task workflows are pending. |
| 20–21, 28 | Environment, irrigation and IoT | Supabase telemetry reads and recommendation prototypes. Ingestion, calibration, physical control and safety verification are hardware-dependent. |
| 22–25, 43 | Research, cross-nursery learning, explainability and MLOps | Training and monitoring utilities exist. Real evaluation data and approval workflow are pending. |
| 26–27 | NFC, QR and offline capture | Local QR demo. NFC, migration and offline field sync pending. |
| 29–31 | Alerts, analytics and user experience | Reporting, dashboard endpoints and React fragments exist. Prototype values and deployment gaps are listed in the inventory. |
| 32–34 | Database, architecture and security | FastAPI and Supabase retained. Supabase now validates access tokens. Lifecycle writes use a transactional migration with restricted function grants. Existing security DDL depends on an external schema. |
| 35–36 | Performance and verification | HTTP and isolated PostgreSQL checks added. Concurrent staging, load, accessibility, offline, hardware and agricultural validation remain pending. |
| 37 | Documentation | Six Phase 0 artifacts created. Further domain and deployment documentation follows implemented capabilities. |
