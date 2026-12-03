# Database architecture

The application consumes an external PlantIQ Supabase database. Migration `001_security_tables.sql` assumes the existing `public.nurseries` and `public.profiles` tables. Verify installed profile fields and privileges against staging.

`002_plant_lifecycle.sql` expects `public.plants.id` to be a UUID primary or unique key and `public.plants.nursery_id` to be a UUID. It adds a single event table, an index for nursery-qualified history, and two database functions executable only by the service role. Apply as the database migration owner. The owner must have the rights to read and lock rows in `public.plants`.

The write function checks current plant ownership and locks that plant row within the same transaction as the append. The operation identity is unique per nursery and plant. The prior event position protects writes against stale state, including a return to a formerly recorded stage. Direct table writes are revoked from API roles. The foreign key preserves recorded history by restricting hard deletion of plants with events.

The migration leaves the legacy plant stage column alone. Stage history starts when the first event is recorded. History is separate for each nursery and can be read only while the plant is assigned to that nursery. The eventual transfer and retention policy must define when previous history is disclosed.

Before production rollout, inspect the actual key types and grants, verify using a staging plant and real Supabase token, and review existing hard-delete workflows. If rollback is necessary after use, disable lifecycle writes while retaining the event table and its history.

Apply `003_biological_intelligence.sql` after `002`. It uses the same UUID keys and adds indexed, service-role-only observation and lineage records. Observation and lineage history restrict hard deletion of their referenced plants. Check hosted schema compatibility and existing retention workflows before rollout.
