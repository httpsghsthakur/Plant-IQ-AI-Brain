# Plant lifecycle API

Both operations use `/api/nurseries/{nursery_id}/plants/{plant_id}/lifecycle`. Use UUIDs from the existing PlantIQ database and a Supabase access token. Platform admins may select a nursery. Other roles are bound to the nursery in their profile.

| Method | Permission | Contract |
| --- | --- | --- |
| `GET` | `plants:read` | Newest recorded event first. `limit` defaults to 25 and accepts 1–100. Follow the returned `next_before_position` cursor until null. An existing plant with no recorded lifecycle events returns an empty list. |
| `POST` | `plants:write` | Records a stage and returns the event. Start with `previous_position` null for an empty history. On subsequent writes, supply the latest event's `position`. A retry with the same operation ID, actor and payload returns the original event. |

```json
{
  "operation_id": "0e103ae1-33ab-4d02-bd84-54bc66b84cfb",
  "previous_position": null,
  "new_stage": "graft_healing",
  "reason": "Grafting recorded in the field",
  "evidence": "Paper graft log, entry 143"
}
```

Stage identifiers start with a lowercase ASCII letter and allow lowercase letters, digits, hyphens and underscores up to 64 characters. Reason is required, and evidence is optional text. The API sets the actor and PostgreSQL sets recording time. Events are initially unverified. The first event records a baseline with an unknown previous stage.

The API returns 401 for missing or rejected credentials, 403 for denied access, 404 when the plant is absent from the requested nursery, 409 for stale or conflicting requests, 422 for invalid input, and 503 when the service dependencies are unavailable. For a stale write, fetch the latest history and review the new stage before submitting a new operation ID.

## Biological intelligence

The following paths are relative to `/api/nurseries/{nursery_id}`. Reads use `plants:read` and writes use `plants:write`. The scouting request reads existing evidence.

| Method and path | Contract |
| --- | --- |
| `POST /plants/{plant_id}/observations` | Submit `operation_id`, `observed_at` with a timezone, `method`, and one of `height_cm`, `stem_diameter_mm`, or `inspection` as `metric`. Measurements require positive `value` and accept `uncertainty` in the same unit. Inspections require `notes`. A retry with matching evidence and actor returns the original record. |
| `GET /plants/{plant_id}/digital-twin` | Returns recorded lifecycle, up to 25 observations per metric, and measured change between the latest two distinct observation times in the returned series. Optional `as_of` selects records both observed and entered by the cutoff. Missing evidence remains empty and predictive status is `insufficient_data`. |
| `POST /plants/{plant_id}/lineage` | Submit `operation_id`, `source_plant_id`, `relationship` (`mother`, `scion`, or `rootstock`), and `evidence`. Links are reported provenance. Cycles, cross-nursery links, and conflicting replacements are rejected. |
| `GET /plants/{plant_id}/lineage` | Fetch direct links in `sources` or `descendants` direction. Use the returned `next_before_position` as a cursor. |
| `POST /scouting/queue` | Submit 1–100 `plant_ids`. The queue includes distinct plants currently in the nursery and lists uninspected plants first, followed by the oldest recorded inspections. Each inspected entry includes its evidence position. |

The existing `POST /api/ai/vision/disease` returns `status: abstained` when there is no configured PlantIQ-trained model or usable model result. Pass the optional `crop` query parameter to reject unsupported crops and predictions that disagree with the reported crop. An image candidate carries an uncalibrated score and its model artifact hash. Restart the service after changing the selected [local model](LOCAL_MODEL_TRAINING.md).
