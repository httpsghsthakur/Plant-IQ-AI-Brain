"""Server-only RPC transport for nursery-scoped plant operations."""

import logging

import httpx
from fastapi import HTTPException

import config

logger = logging.getLogger(__name__)


async def plant_rpc(
    name: str,
    payload: dict,
    *,
    not_found: str = "Plant not found",
    conflict: str,
    invalid: str = "Invalid plant record",
) -> list[dict]:
    key = config.SUPABASE_SERVICE_ROLE_KEY
    if not config.SUPABASE_URL or not key:
        raise HTTPException(503, "Plant storage is not configured")

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.post(
                f"{config.SUPABASE_URL.rstrip('/')}/rest/v1/rpc/{name}",
                headers={"apikey": key, "Authorization": f"Bearer {key}"},
                json=payload,
            )
        if response.status_code == 404 and response.json().get("code") == "PT404":
            raise HTTPException(404, not_found)
        if response.status_code == 409 and response.json().get("code") == "PT409":
            raise HTTPException(409, conflict)
        if response.status_code == 422 and response.json().get("code") == "PT422":
            raise HTTPException(422, invalid)
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("Unexpected database result shape")
        return rows
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Plant database RPC %s failed (%s)", name, type(exc).__name__)
        raise HTTPException(503, "Plant storage unavailable") from exc
