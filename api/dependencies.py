"""
PlantIQ AI Brain — API Dependencies
FastAPI Depends() injections for authentication, authorization, and tenant isolation.
Every protected endpoint uses these dependencies.
"""
import logging
from typing import Optional

from fastapi import Depends, Query, Request, HTTPException

from security.jwt_validator import get_current_user, get_optional_user, CurrentUser
from security.rbac import require_permission, require_role, require_any_permission, UserRole, resolve_permissions
from security.tenant_isolation import verify_nursery_access
from security.audit import audit_service
from security.rate_limiter import rate_limit_middleware, rate_limit_by_ip

logger = logging.getLogger("plantiq.deps")


# ─── Authenticated User (required) ──────────────────────────────────────
async def get_user(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Get the authenticated user. Raises 401 if not authenticated."""
    return user


# ─── Authenticated User (optional, for public endpoints) ────────────────
async def get_user_optional(user: Optional[CurrentUser] = Depends(get_optional_user)) -> Optional[CurrentUser]:
    """Get the authenticated user if present, None otherwise."""
    return user


# ─── Verified Nursery ID ────────────────────────────────────────────────
async def get_verified_nursery(
    request: Request,
    nursery_id: str = Query(..., description="Nursery ID to scope the request"),
    user: CurrentUser = Depends(get_current_user),
) -> str:
    """
    Extract nursery_id from query params and verify the authenticated user
    has access to it. Returns the verified nursery_id.
    
    - Super Admin / Platform Admin: access any nursery
    - All others: must match user's nursery_id
    """
    verified_id = verify_nursery_access(nursery_id, user)

    # Audit cross-tenant access attempts (even successful ones for super admins)
    if user.nursery_id and nursery_id != user.nursery_id:
        try:
            await audit_service.log_data_access(
                user_id=user.id,
                nursery_id=nursery_id,
                resource_type="nursery",
                resource_id=nursery_id,
                action="cross_tenant_access",
                request_id=getattr(request.state, "request_id", None),
            )
        except Exception:
            pass  # Never block requests for audit failures

    return verified_id


# ─── Combined: Auth + Nursery Verification ──────────────────────────────
class AuthenticatedNurseryRequest:
    """
    Dependency that provides both authenticated user and verified nursery_id.
    Use this for most AI dashboard endpoints.
    
    Usage:
        @router.get("/my-endpoint")
        async def my_endpoint(ctx: AuthenticatedNurseryRequest = Depends()):
            user = ctx.user
            nursery_id = ctx.nursery_id
    """

    def __init__(
        self,
        request: Request,
        nursery_id: str = Query(..., description="Nursery ID"),
        user: CurrentUser = Depends(get_current_user),
    ):
        self.user = user
        self.nursery_id = verify_nursery_access(nursery_id, user)
        self.request = request
        self.request_id = getattr(request.state, "request_id", None)
        from security.jwt_validator import _extract_bearer_token
        self.token = _extract_bearer_token(request)


# ─── Permission-gated dependencies ──────────────────────────────────────

def require_ai_access():
    """Dependency: user must have ai:predictions permission."""
    return require_permission("ai:predictions")


def require_finance_read():
    """Dependency: user must have finance:read permission."""
    return require_permission("finance:read")


def require_finance_write():
    """Dependency: user must have finance:write permission."""
    return require_permission("finance:write")


def require_worker_read():
    """Dependency: user must have workers:read permission."""
    return require_permission("workers:read")


def require_admin():
    """Dependency: user must have admin:users permission."""
    return require_permission("admin:users")


def require_system_admin():
    """Dependency: user must have admin:system permission (super admin only)."""
    return require_permission("admin:system")


# ─── Rate-limited dependencies ──────────────────────────────────────────

def ai_rate_limit():
    """Rate limit for AI inference endpoints."""
    return rate_limit_middleware("30/minute")


def chat_rate_limit():
    """Rate limit for chat endpoints."""
    return rate_limit_middleware("15/minute")


def upload_rate_limit():
    """Rate limit for file upload endpoints."""
    return rate_limit_middleware("10/minute")


def auth_rate_limit():
    """Rate limit for authentication endpoints."""
    return rate_limit_by_ip("10/minute")
