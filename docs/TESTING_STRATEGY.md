# Verification

Run the application tests after installing the Python dependencies.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The HTTP tests use an in-process ASGI client and an HTTP fixture for Supabase. They check authentication, provided profile permissions, tenant scope, validated payloads, pagination, actor binding and error mapping.

Run the migration test against an isolated PostgreSQL runtime. The fixture creates only the established plant identity contract and Supabase role names.

```powershell
npm install --prefix .venv/pg-test --no-audit --no-fund @electric-sql/pglite@0.6.1
node tests/lifecycle_migration.mjs .venv/pg-test
```

The migration test checks lifecycle transitions, idempotent observation and lineage writes, genealogy cycles, historical cutoffs, cursor ordering, nursery boundaries and database permissions. It also runs a 100-candidate scouting query in an isolated PostgreSQL fixture with 100,000 plant IDs. Real Supabase authentication, deployed privileges, simultaneous connections, and production workload behavior require staging validation.
