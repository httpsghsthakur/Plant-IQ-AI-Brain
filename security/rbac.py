"""
PlantIQ AI Brain — Role-Based & Policy-Based Access Control
Defines role hierarchy, permission mappings, and FastAPI dependency
factories for endpoint-level authorization.
"""

import logging
from enum import IntEnum
from typing import List

from fastapi import Depends, HTTPException, status

from security.jwt_validator import CurrentUser, get_current_user

logger = logging.getLogger("plantiq.security.rbac")

# ──────────────────────────────────────────────────────────────────────────────
# Role hierarchy (lower value = higher privilege)
# ──────────────────────────────────────────────────────────────────────────────

class UserRole(IntEnum):
    """
    Ordered role hierarchy.  Lower ordinal = more privileged.
    ``IntEnum`` enables natural ``<=`` comparisons for hierarchy checks.
    """
    super_admin = 0
    platform_admin = 1
    nursery_owner = 2
    manager = 3
    worker = 4
    viewer = 5
    auditor = 6


# ──────────────────────────────────────────────────────────────────────────────
# Permission catalogue
# ──────────────────────────────────────────────────────────────────────────────

ALL_PERMISSIONS: List[str] = [
    # Plants
    "plants:read",
    "plants:write",
    "plants:delete",
    # Finance
    "finance:read",
    "finance:write",
    "finance:export",
    # AI / ML
    "ai:predictions",
    "ai:train",
    "ai:configure",
    # Workers
    "workers:read",
    "workers:write",
    "workers:schedule",
    # Sensors / IoT
    "sensors:read",
    "sensors:configure",
    "sensors:calibrate",
    # Audit
    "audit:read",
    "audit:export",
    # Administration
    "admin:users",
    "admin:system",
    "admin:billing",
    # Nurseries
    "nurseries:read",
    "nurseries:write",
    "nurseries:delete",
    # Reports
    "reports:read",
    "reports:generate",
    # Chat / Advisor
    "chat:use",
    "chat:admin",
    # QR / Tracking
    "qr:read",
    "qr:generate",
    # Inventory
    "inventory:read",
    "inventory:write",
]


PERMISSIONS: dict[str, List[str]] = {
    # ── Super Admin — unrestricted ────────────────────────────────────
    "super_admin": list(ALL_PERMISSIONS),

    # ── Platform Admin — everything except low-level system controls ──
    "platform_admin": [
        p for p in ALL_PERMISSIONS if p != "admin:system"
    ],

    # ── Nursery Owner — full nursery-scoped access ────────────────────
    "nursery_owner": [
        "plants:read", "plants:write", "plants:delete",
        "finance:read", "finance:write", "finance:export",
        "ai:predictions", "ai:train", "ai:configure",
        "workers:read", "workers:write", "workers:schedule",
        "sensors:read", "sensors:configure", "sensors:calibrate",
        "audit:read", "audit:export",
        "admin:users",
        "nurseries:read", "nurseries:write",
        "reports:read", "reports:generate",
        "chat:use", "chat:admin",
        "qr:read", "qr:generate",
        "inventory:read", "inventory:write",
    ],

    # ── Manager — day-to-day operations ───────────────────────────────
    "manager": [
        "plants:read", "plants:write",
        "finance:read",
        "ai:predictions",
        "workers:read", "workers:write", "workers:schedule",
        "sensors:read", "sensors:configure",
        "audit:read",
        "nurseries:read",
        "reports:read", "reports:generate",
        "chat:use",
        "qr:read", "qr:generate",
        "inventory:read", "inventory:write",
    ],

    # ── Worker — limited operational access ───────────────────────────
    "worker": [
        "plants:read", "plants:write",
        "sensors:read",
        "nurseries:read",
        "reports:read",
        "chat:use",
        "qr:read",
        "inventory:read",
    ],

    # ── Viewer — read-only ────────────────────────────────────────────
    "viewer": [
        "plants:read",
        "finance:read",
        "sensors:read",
        "nurseries:read",
        "reports:read",
        "chat:use",
        "qr:read",
        "inventory:read",
    ],

    # ── Auditor — read + audit-specific ───────────────────────────────
    "auditor": [
        "plants:read",
        "finance:read", "finance:export",
        "workers:read",
        "sensors:read",
        "audit:read", "audit:export",
        "nurseries:read",
        "reports:read",
        "qr:read",
        "inventory:read",
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# Permission resolution
# ──────────────────────────────────────────────────────────────────────────────

def resolve_permissions(role: str) -> List[str]:
    """
    Return the list of permission strings granted to the given *role*.
    Falls back to an empty list for unknown roles.
    """
    perms = PERMISSIONS.get(role, [])
    if not perms:
        logger.warning("Unknown or unmapped role '%s' — zero permissions granted", role)
    return list(perms)  # return a copy to avoid mutation


def _parse_role(role_str: str) -> UserRole:
    """
    Safely convert a role string to the ``UserRole`` enum.
    Raises ``HTTPException(403)`` for unrecognised roles.
    """
    try:
        return UserRole[role_str]
    except KeyError:
        logger.warning("Unrecognised role '%s' during hierarchy check", role_str)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient privileges",
        )


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI dependency factories
# ──────────────────────────────────────────────────────────────────────────────

def require_permission(permission: str):
    """
    Return a FastAPI dependency that enforces a **single** permission.

    Usage::

        @router.post("/plants")
        async def create_plant(
            user: CurrentUser = Depends(require_permission("plants:write")),
        ):
            ...
    """

    async def _check(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if permission not in user.permissions:
            logger.warning(
                "RBAC DENIED: user=%s role=%s missing permission=%s",
                user.id, user.role, permission,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied: '{permission}' required",
            )
        logger.debug(
            "RBAC OK: user=%s role=%s permission=%s",
            user.id, user.role, permission,
        )
        return user

    return _check


def require_any_permission(*permissions: str):
    """
    Return a FastAPI dependency that enforces **at least one** of the listed
    permissions.

    Usage::

        @router.get("/reports")
        async def reports(
            user: CurrentUser = Depends(require_any_permission("reports:read", "audit:read")),
        ):
            ...
    """
    if not permissions:
        raise ValueError("require_any_permission requires at least one permission string")

    async def _check(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if not any(p in user.permissions for p in permissions):
            logger.warning(
                "RBAC DENIED: user=%s role=%s missing any of permissions=%s",
                user.id, user.role, permissions,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied: one of {list(permissions)} required",
            )
        logger.debug(
            "RBAC OK: user=%s role=%s has one of %s",
            user.id, user.role, permissions,
        )
        return user

    return _check


def require_role(min_role: UserRole):
    """
    Return a FastAPI dependency that enforces a **minimum role level** in the
    hierarchy.  Lower ``UserRole`` ordinal = higher privilege, so the check is
    ``user_role <= min_role``.

    Usage::

        @router.delete("/nursery/{id}")
        async def delete_nursery(
            user: CurrentUser = Depends(require_role(UserRole.nursery_owner)),
        ):
            ...
    """

    async def _check(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        user_role = _parse_role(user.role)
        if user_role > min_role:
            logger.warning(
                "RBAC DENIED: user=%s role=%s (level %d) below required %s (level %d)",
                user.id, user.role, user_role.value, min_role.name, min_role.value,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient role: '{min_role.name}' or higher required",
            )
        logger.debug(
            "RBAC OK: user=%s role=%s meets minimum %s",
            user.id, user.role, min_role.name,
        )
        return user

    return _check
