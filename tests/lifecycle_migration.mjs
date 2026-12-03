import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";

// Install PGlite into an isolated prefix and pass that prefix as argv[2].
const require = createRequire(resolve(process.argv[2], "package.json"));
const { PGlite } = require("@electric-sql/pglite");
const db = new PGlite();

try {
  await db.exec(`
    CREATE ROLE anon;
    CREATE ROLE authenticated;
    CREATE ROLE service_role;
    CREATE TABLE public.plants (id uuid PRIMARY KEY, nursery_id uuid NOT NULL, stage text);
  `);
  await db.exec(await readFile(new URL("../migrations/002_plant_lifecycle.sql", import.meta.url), "utf8"));

  const id = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
  const [nursery, otherNursery, plant, actor, operation, secondOperation, thirdOperation] =
    [1, 2, 3, 4, 5, 6, 7].map(id);
  await db.query("INSERT INTO public.plants VALUES ($1, $2, 'legacy_stage')", [plant, nursery]);
  await db.exec("SET ROLE service_role");

  const record = (op, prior, stage, reason = "Field record", tenant = nursery, worker = actor) =>
    db.query("SELECT * FROM public.record_plant_lifecycle_event($1,$2,$3,$4,$5,$6,$7,$8)",
      [tenant, plant, op, worker, prior, stage, reason, null]);
  const history = (tenant, before = null, limit = 25) =>
    db.query("SELECT * FROM public.list_plant_lifecycle_events($1,$2,$3,$4)",
      [tenant, plant, before, limit]);

  assert.deepEqual((await history(nursery)).rows, []);
  const first = (await record(operation, null, "grafting")).rows[0];
  assert.equal(first.previous_stage, null);
  assert.equal(first.actor_id, actor);
  assert.equal(first.verification_status, "unverified");
  const second = (await record(secondOperation, first.position, "graft_healing")).rows[0];
  assert.equal(second.previous_stage, "grafting");
  assert.deepEqual((await record(operation, null, "grafting")).rows, [first]);
  await assert.rejects(record(operation, null, "grafting", "Different reason"), { code: "PT409" });
  await assert.rejects(record(operation, null, "grafting", "Field record", nursery, id(8)), { code: "PT409" });
  await assert.rejects(record(thirdOperation, first.position, "hardening"), { code: "PT409" });
  await assert.rejects(record(thirdOperation, second.position, "graft_healing"), { code: "PT409" });
  await assert.rejects(record(thirdOperation, second.position, "Not a stage"), { code: "23514" });
  await assert.rejects(record(thirdOperation, null, "hardening", "Field record", otherNursery), { code: "PT404" });
  await assert.rejects(history(otherNursery), { code: "PT404" });
  assert.deepEqual((await history(nursery, null, 1)).rows, [second]);
  assert.deepEqual((await history(nursery, second.position)).rows, [first]);
  await assert.rejects(db.exec("DELETE FROM public.plant_lifecycle_events"), { code: "42501" });

  for (const role of ["anon", "authenticated"]) {
    await db.exec(`SET ROLE ${role}`);
    await assert.rejects(history(nursery), { code: "42501" });
    await assert.rejects(record(thirdOperation, second.position, "hardening"), { code: "42501" });
  }
  await db.exec("RESET ROLE");
  assert.deepEqual((await db.query("SELECT stage FROM public.plants")).rows, [{ stage: "legacy_stage" }]);
  await db.query("UPDATE public.plants SET nursery_id = $1 WHERE id = $2", [otherNursery, plant]);
  await db.exec("SET ROLE service_role");
  await assert.rejects(history(nursery), { code: "PT404" });
  assert.deepEqual((await history(otherNursery)).rows, []);
  console.log("Lifecycle migration checks passed.");

  await db.exec("RESET ROLE");
  await db.exec(await readFile(new URL("../migrations/003_biological_intelligence.sql", import.meta.url), "utf8"));
  const [child, source, ancestor, foreignPlant] = [20, 21, 22, 23].map(id);
  await db.query("INSERT INTO public.plants (id,nursery_id) VALUES ($1,$5),($2,$5),($3,$5),($4,$6)",
    [child, source, ancestor, foreignPlant, nursery, otherNursery]);
  await db.exec("SET ROLE service_role");

  const observe = (op, metric, value, time, notes = null, tenant = nursery) => db.query(
    "SELECT * FROM public.record_plant_observation($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
    [tenant, child, op, actor, metric, value, null, "field log", notes, time],
  );
  const twin = (tenant = nursery, cutoff = null) => db.query(
    "SELECT snapshot FROM public.read_plant_twin($1,$2,$3)", [tenant, child, cutoff],
  );
  const link = (plantId, sourceId, op, relationship, evidence = "Propagation register") => db.query(
    "SELECT * FROM public.record_plant_lineage($1,$2,$3,$4,$5,$6,$7)",
    [nursery, plantId, sourceId, op, actor, relationship, evidence],
  );
  const lineage = (plantId, direction, before = null, limit = 25) => db.query(
    "SELECT * FROM public.list_plant_lineage($1,$2,$3,$4,$5)", [nursery, plantId, direction, before, limit],
  );
  const scout = () => db.query("SELECT * FROM public.prioritize_plant_inspections($1,$2)",
    [nursery, [child, source, child, foreignPlant]]);

  const emptyTwin = (await twin()).rows[0].snapshot;
  assert.equal(emptyTwin.lifecycle, null);
  assert.deepEqual(emptyTwin.observations, { height_cm: [], stem_diameter_mm: [], inspection: [] });
  await db.query("SELECT * FROM public.record_plant_lifecycle_event($1,$2,$3,$4,$5,$6,$7,$8)",
    [nursery, child, id(33), actor, null, "hardening", "Field record", null]);
  const observation = (await observe(id(30), "height_cm", 21, "2020-01-01T08:00:00Z")).rows[0];
  assert.deepEqual((await observe(id(30), "height_cm", 21, "2020-01-01T08:00:00Z")).rows, [observation]);
  await assert.rejects(observe(id(30), "height_cm", 25, "2020-01-01T08:00:00Z"), { code: "PT409" });
  await assert.rejects(observe(id(31), "height_cm", 25, "9999-01-01T08:00:00Z"), { code: "PT422" });
  await assert.rejects(observe(id(31), "height_cm", -10, "2020-01-01T08:00:00Z"), { code: "23514" });
  await assert.rejects(observe(id(31), "height_cm", 1, "2020-01-01T08:00:00Z", null, otherNursery), { code: "PT404" });
  const inspection = (await observe(id(32), "inspection", null, "2020-01-02T08:00:00Z", "Canopy and stem inspected")).rows[0];
  const currentTwin = (await twin()).rows[0].snapshot;
  assert.equal(currentTwin.lifecycle.new_stage, "hardening");
  assert.equal(currentTwin.observations.height_cm[0].value, 21);
  const historicalTwin = (await twin(nursery, "2020-01-03T08:00:00Z")).rows[0].snapshot;
  assert.deepEqual(historicalTwin.observations.height_cm, []);
  assert.equal(historicalTwin.lifecycle, null);
  await assert.rejects(twin(otherNursery), { code: "PT404" });
  const scouting = (await scout()).rows;
  assert.deepEqual(scouting.map((row) => row.plant_id), [source, child]);
  assert.equal(scouting[0].observation_position, null);
  assert.equal(scouting[1].observation_position, inspection.position);

  const firstLink = (await link(child, source, id(40), "scion")).rows[0];
  assert.deepEqual((await link(child, source, id(40), "scion")).rows, [firstLink]);
  await link(source, ancestor, id(41), "mother");
  await assert.rejects(link(ancestor, child, id(42), "rootstock"), { code: "PT409" });
  await assert.rejects(link(child, ancestor, id(43), "scion"), { code: "PT409" });
  await assert.rejects(link(child, foreignPlant, id(44), "rootstock"), { code: "PT404" });
  assert.deepEqual((await lineage(child, "sources")).rows, [firstLink]);
  assert.deepEqual((await lineage(source, "descendants")).rows, [firstLink]);
  assert.deepEqual((await lineage(source, "descendants", firstLink.position)).rows, []);
  await db.exec("RESET ROLE");
  await db.query("UPDATE public.plants SET nursery_id = $1 WHERE id = $2", [otherNursery, source]);
  await db.exec("SET ROLE service_role");
  assert.deepEqual((await lineage(child, "sources")).rows, []);
  await db.exec("SET ROLE authenticated");
  await assert.rejects(twin(), { code: "42501" });
  await assert.rejects(lineage(child, "sources"), { code: "42501" });
  await assert.rejects(scout(), { code: "42501" });
  console.log("Biological intelligence migration checks passed.");

  await db.exec("RESET ROLE");
  const scaleNursery = id(50);
  await db.query(`INSERT INTO public.plants (id, nursery_id)
    SELECT md5('scale:' || n)::uuid, $1 FROM generate_series(1, 100000) AS n`, [scaleNursery]);
  await db.exec("ANALYZE public.plants; SET ROLE service_role");
  const candidates = (await db.query(
    "SELECT array_agg(md5('scale:' || n)::uuid ORDER BY n) AS ids FROM generate_series(1, 100) AS n",
  )).rows[0].ids;
  const start = performance.now();
  const queue = (await db.query("SELECT * FROM public.prioritize_plant_inspections($1,$2)",
    [scaleNursery, candidates])).rows;
  assert.equal(queue.length, 100);
  assert.deepEqual(queue.map((row) => row.plant_id), [...candidates].sort());
  assert.ok(queue.every((row) => row.observation_position === null));
  console.log(`100-candidate scouting query on 100,000 plant IDs: ${Math.round(performance.now() - start)} ms (isolated fixture).`);
} finally {
  await db.close();
}
