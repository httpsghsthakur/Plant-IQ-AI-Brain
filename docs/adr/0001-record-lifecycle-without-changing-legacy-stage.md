# ADR 0001 — Record lifecycle history alongside legacy stages

**Status** Accepted for Phase 1 milestone 1.

The existing application fetches plants from a hosted database whose full schema and writer contracts are unavailable in this repo. The analytics pipeline already reads the legacy stage directly.

Use the existing plant UUID and append a nursery-scoped lifecycle event in PostgreSQL. A transactional function checks the owning nursery, takes a row lock, validates the previous event position and records the new event. Operational roles and actor identity come from the authenticated request. Store neither a synthetic baseline nor a forecast in the event stream.

Updating the legacy stage during the same transaction would couple the feature to an unverified enum or vocabulary and conflict with external writers. Keeping separate histories allows additive rollout. A staging schema review, vocabulary mapping and ownership agreement are needed before unifying the two read paths. Plants with captured events require a retention policy before hard deletion.
