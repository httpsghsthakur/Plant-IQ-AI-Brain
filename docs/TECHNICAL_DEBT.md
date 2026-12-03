# Technical debt

| Priority | Finding | Acceptance evidence |
| --- | --- | --- |
| Critical | Baseline JWT code disables signature, expiry, issuer, and audience checks, elevates a generic auth role, and allows unresolved nursery membership in the tenant checker. | Reject unauthenticated, unassigned, and cross-nursery requests in regression tests. |
| High | `DataService` sets bearer credentials on a shared client and caches by nursery alone, independent of the calling authorization context. | Concurrent requests use isolated credentials and cache boundaries. |
| High | Local QR writes and public reads use separate storage and access rules. | Verify ownership, restrict private writes, and map legacy identifiers to canonical plants. |
| High | Existing database migration assumes external schema. Profile RLS refers back to profiles and restrictive policies require compatible permissive policies. | Compare staging grants and DDL and test real authenticated roles before rollout. |
| High | Legacy analytics substitute measurements, derive fabricated histories, and mix real values with placeholders. | Reject unavailable inputs with explicit evidence and provenance. |
| Medium | Two routes register `GET /api/ai/dashboard`. | Distinguish intended contracts and preserve supported callers. |
| Medium | Whole-table reads, no explicit read pagination, repeated conversions and per-process cache. | Measure query counts and latency with realistic nursery and telemetry volumes. |
| Medium | Frontend has no build entry and no application tests. Python application tests are ignored by default. | Establish repeatable builds and tracked verification. |
| Medium | Tracked generated data, model binaries, npm modules, and a historical log. | Document provenance and retention, and measure image and checkout size. |
