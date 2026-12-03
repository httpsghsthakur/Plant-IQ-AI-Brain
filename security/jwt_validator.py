"""Validate Supabase access tokens and load application roles from profiles."""

import logging
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field

import config

logger = logging.getLogger("plantiq.security.jwt")
bearer_scheme = HTTPBearer(auto_error=False, bearerFormat="JWT")


class CurrentUser(BaseModel):
    id: str
    email: str
    role: str
    nursery_id: str | None = None
    permissions: list[str] = Field(default_factory=list)
    session_id: str


def _extract_bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return token.strip() or None
    return None


def _authentication_required() -> HTTPException:
    return HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})


async def _decode_and_build_user(token: str) -> CurrentUser:
    if not (config.SUPABASE_URL and config.SUPABASE_KEY and config.SUPABASE_SERVICE_ROLE_KEY):
        raise HTTPException(503, "Authentication service is not configured")

    base_url = config.SUPABASE_URL.rstrip("/")
    service_key = config.SUPABASE_SERVICE_ROLE_KEY
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            identity = await client.get(
                f"{base_url}/auth/v1/user",
                headers={"apikey": config.SUPABASE_KEY, "Authorization": f"Bearer {token}"},
            )
            if identity.status_code in (400, 401, 403):
                raise _authentication_required()
            identity.raise_for_status()
            account = identity.json()
            user_id = str(UUID(account["id"]))

            profile_response = await client.get(
                f"{base_url}/rest/v1/profiles",
                headers={"apikey": service_key, "Authorization": f"Bearer {service_key}"},
                params={"id": f"eq.{user_id}", "select": "nursery_id,role", "limit": 1},
            )
            profile_response.raise_for_status()
            rows = profile_response.json()
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Supabase authentication or profile lookup failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Authentication service unavailable") from exc

    if not rows:
        raise HTTPException(403, "No PlantIQ profile assigned")
    profile = rows[0]
    role = profile.get("role") or ""
    from security.rbac import resolve_permissions

    permissions = resolve_permissions(role)
    if not permissions:
        raise HTTPException(403, "No PlantIQ role assigned")

    # The identity provider has already validated the token. Claims here supply
    # session display metadata only. Authorization comes from the profile.
    try:
        claims = jwt.get_unverified_claims(token)
    except JWTError:
        claims = {}
    session_id = claims.get("session_id") or claims.get("sid") or ""
    return CurrentUser(
        id=user_id,
        email=account.get("email") or "",
        role=role,
        nursery_id=profile.get("nursery_id"),
        permissions=permissions,
        session_id=str(session_id),
    )


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> CurrentUser:
    token = credentials.credentials.strip() if credentials else ""
    if not token:
        raise _authentication_required()
    return await _decode_and_build_user(token)


async def get_optional_user(request: Request) -> CurrentUser | None:
    token = _extract_bearer_token(request)
    if token:
        try:
            return await _decode_and_build_user(token)
        except HTTPException:
            logger.debug("Optional authentication did not resolve a user")
    return None
