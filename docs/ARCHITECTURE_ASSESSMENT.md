# Architecture assessment

Keep FastAPI and Supabase PostgreSQL. The backend is already a modular monolith. Put each new operational domain behind typed routes and small services, and place integrity rules in database transactions. PostgreSQL should own tenant-qualified identity and operational history. Pandas and model services should consume scoped, paginated data for analytics.

The hosted Supabase schema is an external contract. Obtain staging DDL for plants, profiles, nurseries, zones and existing references before adding migrations that alter those tables. Prefer additive migrations and explicit mapping over copying records into a second plant registry.

Capture lifecycle history separately from legacy stage fields until the canonical stage vocabulary and all writers are identified. Use the authenticated actor, recorded time, previous state, reason, and verification status to support audit and eventual historical reconstruction.

Keep tenant permissions explicit across API and database boundaries. Eliminate shared authentication state before expanding analytics. Group offline mutations around stable operation IDs and same-transaction writes. Validate crop models and hardware against evidence from their intended environments before enabling operational decisions.
