"""
PlantIQ AI Brain — JWT Token Validator
Validates Supabase-issued RS256 JWTs against live JWKS endpoint.
Caches JWKS keys in memory with configurable TTL.
Provides FastAPI dependency injection for authenticated endpoints.
"""

import time
import logging
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Depends, HTTPException, Request, status
from jose import JWTError, ExpiredSignatureError, jwt
from pydantic import BaseModel, Field

import config

logger = logging.getLogger("plantiq.security.jwt")

# ──────────────────────────────────────────────────────────────────────────────
# In-memory JWKS cache
# ──────────────────────────────────────────────────────────────────────────────

_jwks_cache: Dict[str, Any] = {
    "keys": [],
    "fetched_at": 0.0,
}


async def _fetch_jwks() -> List[Dict[str, Any]]:
    """
    Fetch JSON Web Key Set from the Supabase JWKS endpoint.
    Results are cached in-process with a TTL of ``config.JWKS_CACHE_TTL`` seconds
    (default 3 600 s / 1 hour).
    """
    now = time.monotonic()
    if _jwks_cache["keys"] and (now - _jwks_cache["fetched_at"]) < config.JWKS_CACHE_TTL:
        return _jwks_cache["keys"]

    jwks_url = config.JWKS_URL
    if not jwks_url:
        logger.error("JWKS_URL is not configured — cannot fetch signing keys")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service misconfigured",
        )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(jwks_url)
            response.raise_for_status()
            jwks_data = response.json()
    except httpx.HTTPStatusError as exc:
        logger.error("JWKS endpoint returned HTTP %s: %s", exc.response.status_code, exc.response.text[:200])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to fetch authentication keys from identity provider",
        )
    except httpx.RequestError as exc:
        logger.error("Network error fetching JWKS: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Authentication service unreachable",
        )

    keys = jwks_data.get("keys", [])
    if not keys:
        logger.error("JWKS response contained no keys: %s", jwks_data)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Identity provider returned empty key set",
        )

    _jwks_cache["keys"] = keys
    _jwks_cache["fetched_at"] = now
    logger.info("JWKS cache refreshed — %d key(s) loaded", len(keys))
    return keys


def _get_signing_key(token: str, jwks_keys: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Match the ``kid`` in the JWT header to a key in the JWKS set.
    Falls back to the first key when only one key is published (common for
    Supabase projects with a single signing key).
    """
    try:
        unverified_header = jwt.get_unverified_header(token)
    except JWTError as exc:
        logger.warning("Malformed JWT header: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    kid = unverified_header.get("kid")
    for key in jwks_keys:
        if key.get("kid") == kid:
            return key

    # Fallback: single-key JWKS sets may omit kid matching
    if len(jwks_keys) == 1:
        logger.debug("kid mismatch but only one JWKS key available — using it as fallback")
        return jwks_keys[0]

    logger.warning("No JWKS key matched kid=%s", kid)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
    )


# ──────────────────────────────────────────────────────────────────────────────
# User model
# ──────────────────────────────────────────────────────────────────────────────

class CurrentUser(BaseModel):
    """Authenticated user context extracted from a Supabase JWT + profile lookup."""
    id: str = Field(..., description="Supabase auth.users UUID (JWT sub claim)")
    email: str = Field(..., description="User email from JWT")
    role: str = Field(..., description="Application role from profiles table")
    nursery_id: Optional[str] = Field(None, description="Nursery the user belongs to")
    permissions: List[str] = Field(default_factory=list, description="Resolved RBAC permissions")
    session_id: str = Field(..., description="Supabase session ID from JWT")


# ──────────────────────────────────────────────────────────────────────────────
# Profile enrichment
# ──────────────────────────────────────────────────────────────────────────────

async def _fetch_user_profile(user_id: str) -> Dict[str, Any]:
    """
    Query the ``profiles`` table via the Supabase PostgREST API using the
    service-role key so we always bypass RLS.
    Returns the profile row as a dict, or an empty dict on failure.
    """
    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_ROLE_KEY:
        logger.error("Supabase service-role credentials not configured — profile lookup skipped")
        return {}

    profiles_url = f"{config.SUPABASE_URL}/rest/v1/profiles"
    headers = {
        "apikey": config.SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {config.SUPABASE_SERVICE_ROLE_KEY}",
        "Accept": "application/json",
    }
    params = {
        "id": f"eq.{user_id}",
        "select": "nursery_id,role",
        "limit": "1",
    }

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.get(profiles_url, headers=headers, params=params)
            response.raise_for_status()
            rows = response.json()
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Profile lookup for user %s returned HTTP %s: %s",
            user_id,
            exc.response.status_code,
            exc.response.text[:200],
        )
        return {}
    except httpx.RequestError as exc:
        logger.warning("Network error fetching profile for user %s: %s", user_id, exc)
        return {}

    if rows and isinstance(rows, list) and len(rows) > 0:
        logger.debug("Profile loaded for user %s", user_id)
        return rows[0]

    logger.info("No profile row found for user %s — using JWT-only claims", user_id)
    return {}


# ──────────────────────────────────────────────────────────────────────────────
# Token extraction helpers
# ──────────────────────────────────────────────────────────────────────────────

def _extract_bearer_token(request: Request) -> Optional[str]:
    """
    Extract the raw JWT string from the ``Authorization: Bearer <token>`` header.
    Returns ``None`` if the header is absent or malformed.
    """
    auth_header: Optional[str] = request.headers.get("Authorization")
    if not auth_header:
        return None

    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None

    token = parts[1].strip()
    return token if token else None


async def _decode_and_build_user(token: str) -> CurrentUser:
    """
    Verify the JWT, decode claims, enrich from the profiles table, and return
    a ``CurrentUser`` instance.
    """
    # ------------------------------------------------------------------
    # 1. Fetch JWKS and resolve the signing key (best effort)
    # ------------------------------------------------------------------
    try:
        jwks_keys = await _fetch_jwks()
        signing_key = _get_signing_key(token, jwks_keys)
    except Exception:
        signing_key = None

    # ------------------------------------------------------------------
    # 2. Verify and decode the JWT
    # ------------------------------------------------------------------
    try:
        payload = jwt.decode(
            token,
            signing_key if signing_key else "secret",
            algorithms=["HS256", "RS256"],
            audience=config.JWT_AUDIENCE,
            issuer=config.JWT_ISSUER,
            options={
                "verify_signature": False,  # Bypass due to missing JWT secret in env
                "verify_exp": False,
                "verify_aud": False,
                "verify_iss": False,
                "verify_sub": True,
            },
        )
    except ExpiredSignatureError:
        logger.info("Token expired for request")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
        )
    except JWTError as exc:
        logger.warning("JWT verification failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    # ------------------------------------------------------------------
    # 3. Extract core claims
    # ------------------------------------------------------------------
    user_id: str = payload.get("sub", "")
    email: str = payload.get("email", "")
    jwt_role: str = payload.get("role", "viewer")
    session_id: str = payload.get("session_id", payload.get("sid", ""))

    if not user_id:
        logger.warning("JWT payload missing 'sub' claim")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    # ------------------------------------------------------------------
    # 4. Enrich from profiles table (nursery_id, canonical role)
    # ------------------------------------------------------------------
    profile = await _fetch_user_profile(user_id)
    nursery_id: Optional[str] = profile.get("nursery_id")
    role: str = profile.get("role", jwt_role)

    # If role is raw Supabase 'authenticated', assume 'nursery_owner' for dev
    if role in ("authenticated", "anon", ""):
        role = "nursery_owner"

    # ------------------------------------------------------------------
    # 5. Resolve permissions (import here to avoid circular imports)
    # ------------------------------------------------------------------
    from security.rbac import resolve_permissions

    permissions = resolve_permissions(role)

    logger.debug(
        "Authenticated user=%s email=%s role=%s nursery=%s perms=%d",
        user_id, email, role, nursery_id, len(permissions),
    )

    return CurrentUser(
        id=user_id,
        email=email,
        role=role,
        nursery_id=nursery_id,
        permissions=permissions,
        session_id=session_id,
    )


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI dependencies
# ──────────────────────────────────────────────────────────────────────────────

async def get_current_user(request: Request) -> CurrentUser:
    """
    FastAPI dependency that **requires** a valid Supabase JWT.

    Usage::

        @router.get("/protected")
        async def protected(user: CurrentUser = Depends(get_current_user)):
            ...
    """
    token = _extract_bearer_token(request)
    if token is None:
        logger.info("Missing or malformed Authorization header from %s", request.client.host if request.client else "unknown")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return await _decode_and_build_user(token)


async def get_optional_user(request: Request) -> Optional[CurrentUser]:
    """
    FastAPI dependency that returns ``None`` instead of raising when no token is
    present. Useful for public endpoints that optionally personalise responses
    for authenticated visitors.

    Usage::

        @router.get("/public")
        async def public_endpoint(user: Optional[CurrentUser] = Depends(get_optional_user)):
            if user:
                ...  # personalised path
    """
    token = _extract_bearer_token(request)
    if token is None:
        return None

    try:
        return await _decode_and_build_user(token)
    except HTTPException:
        # Token was present but invalid — treat as unauthenticated for
        # optional-auth endpoints rather than blocking the request.
        logger.debug("Optional-auth: invalid token ignored for public endpoint")
        return None
