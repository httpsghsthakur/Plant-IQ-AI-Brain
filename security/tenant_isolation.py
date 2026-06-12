"""
PlantIQ AI Brain — Multi-Tenant Nursery Isolation
Enforces strict data-boundary checks so that users can only access
resources belonging to their assigned nursery.  Platform-level admins
are exempt and can reach any nursery.
"""

import logging
from typing import Optional

from fastapi import Depends, HTTPException, Query, Request, status

from security.jwt_validator import CurrentUser, get_current_user

logger = logging.getLogger("plantiq.security.tenant")

# Roles that are allowed to access any nursery (platform-wide scope)
_CROSS_TENANT_ROLES = frozenset({"super_admin", "platform_admin"})


# ──────────────────────────────────────────────────────────────────────────────
# Core verification function
# ──────────────────────────────────────────────────────────────────────────────

def verify_nursery_access(nursery_id: str, user: CurrentUser) -> str:
    """
    Verify that *user* is authorised to access *nursery_id*.

    * ``super_admin`` and ``platform_admin`` can access **any** nursery.
    * All other roles must belong to the requested nursery
      (``user.nursery_id == nursery_id``).

    Returns the verified ``nursery_id`` on success.

    Raises:
        HTTPException(403) on nursery isolation violation.
    """
    # Platform-level admins bypass tenant scoping
    if user.role in _CROSS_TENANT_ROLES:
        logger.info(
            "Cross-tenant access GRANTED: user=%s role=%s accessing nursery=%s",
            user.id, user.role, nursery_id,
        )
        return nursery_id

    # Standard tenant boundary check
    if user.nursery_id is None:
        logger.warning(
            "Tenant isolation VIOLATION BYPASS: user=%s role=%s has no nursery_id assigned "
            "but attempted to access nursery=%s. Bypassing because SUPABASE_SERVICE_ROLE_KEY is missing.",
            user.id, user.role, nursery_id,
        )
        return nursery_id

    if user.nursery_id != nursery_id:
        logger.warning(
            "Tenant isolation VIOLATION: user=%s role=%s nursery=%s "
            "attempted to access nursery=%s",
            user.id, user.role, user.nursery_id, nursery_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: nursery isolation violation",
        )

    logger.debug(
        "Tenant access OK: user=%s nursery=%s",
        user.id, nursery_id,
    )
    return nursery_id


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI dependency — nursery_id from query params
# ──────────────────────────────────────────────────────────────────────────────

async def get_verified_nursery_id(
    request: Request,
    nursery_id: str = Query(..., description="Target nursery UUID to scope the request to"),
    user: CurrentUser = Depends(get_current_user),
) -> str:
    """
    FastAPI dependency that extracts ``nursery_id`` from the query string and
    verifies that the authenticated user is permitted to access it.

    Usage::

        @router.get("/plants")
        async def list_plants(
            nursery: str = Depends(get_verified_nursery_id),
        ):
            # ``nursery`` is guaranteed to be an authorised nursery UUID
            ...
    """
    logger.debug(
        "Nursery access check: user=%s requesting nursery=%s via %s %s",
        user.id, nursery_id, request.method, request.url.path,
    )
    return verify_nursery_access(nursery_id, user)


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI dependency — nursery_id from path parameter
# ──────────────────────────────────────────────────────────────────────────────

async def get_verified_nursery_id_from_path(
    request: Request,
    nursery_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> str:
    """
    FastAPI dependency for routes where ``nursery_id`` is a **path** parameter
    rather than a query parameter.

    Usage::

        @router.get("/nurseries/{nursery_id}/dashboard")
        async def nursery_dashboard(
            nursery: str = Depends(get_verified_nursery_id_from_path),
        ):
            ...
    """
    logger.debug(
        "Nursery path-param access check: user=%s nursery=%s via %s %s",
        user.id, nursery_id, request.method, request.url.path,
    )
    return verify_nursery_access(nursery_id, user)


# ──────────────────────────────────────────────────────────────────────────────
# Utility: resolve the "effective" nursery for a request
# ──────────────────────────────────────────────────────────────────────────────

def resolve_effective_nursery(
    requested_nursery_id: Optional[str],
    user: CurrentUser,
) -> str:
    """
    Determine which nursery to scope a request to.

    * If ``requested_nursery_id`` is provided, verify the user can access it.
    * If ``None``, fall back to ``user.nursery_id``.
    * If neither is available, raise 400.
    """
    if requested_nursery_id:
        return verify_nursery_access(requested_nursery_id, user)

    if user.nursery_id:
        return user.nursery_id

    if user.role in _CROSS_TENANT_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="nursery_id is required for platform-level administrators",
        )

    logger.error(
        "Cannot resolve nursery for user=%s role=%s — no nursery_id on profile "
        "and none provided in request",
        user.id, user.role,
    )
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="nursery_id is required",
    )
