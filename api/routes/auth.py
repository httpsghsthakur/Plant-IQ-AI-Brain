"""
PlantIQ AI Brain — Authentication Routes
Token validation, session management, and user profile endpoints.
"""
import logging
from fastapi import APIRouter, Depends, Request, HTTPException

from security.jwt_validator import get_current_user, CurrentUser
from security.rbac import resolve_permissions
from security.audit import audit_service

logger = logging.getLogger("plantiq.auth")

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.get("/me")
async def get_current_user_profile(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
):
    """
    Get the authenticated user's profile, role, and permissions.
    This endpoint is called by the frontend to verify the session.
    """
    return {
        "status": "success",
        "user": {
            "id": user.id,
            "email": user.email,
            "role": user.role,
            "nursery_id": user.nursery_id,
            "permissions": user.permissions,
            "session_id": user.session_id,
        },
    }


@router.get("/permissions")
async def get_user_permissions(
    user: CurrentUser = Depends(get_current_user),
):
    """Get the full permission set for the current user's role."""
    return {
        "status": "success",
        "role": user.role,
        "permissions": user.permissions,
    }


@router.post("/verify")
async def verify_token(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
):
    """
    Verify the current token is valid.
    Returns 200 if valid, 401 if not.
    """
    # Log successful verification
    try:
        await audit_service.log_auth_event(
            user_id=user.id,
            action="token_verify",
            ip_address=getattr(request.state, "client_ip", "unknown"),
            user_agent=request.headers.get("User-Agent", ""),
            success=True,
            details={"method": "bearer_token"},
        )
    except Exception:
        pass

    return {
        "status": "success",
        "valid": True,
        "user_id": user.id,
        "role": user.role,
        "nursery_id": user.nursery_id,
    }


@router.post("/logout")
async def logout(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
):
    """
    Log the logout event. Actual token invalidation is handled by Supabase.
    """
    try:
        await audit_service.log_auth_event(
            user_id=user.id,
            action="logout",
            ip_address=getattr(request.state, "client_ip", "unknown"),
            user_agent=request.headers.get("User-Agent", ""),
            success=True,
            details={},
        )
    except Exception:
        pass

    return {"status": "success", "message": "Logged out successfully."}


@router.get("/roles")
async def list_available_roles(
    user: CurrentUser = Depends(get_current_user),
):
    """List all available roles and their permissions (admin only)."""
    if "admin:users" not in user.permissions:
        raise HTTPException(status_code=403, detail="Admin access required")

    from security.rbac import ROLE_PERMISSIONS, UserRole

    roles = []
    for role in UserRole:
        roles.append({
            "name": role.value,
            "permissions": ROLE_PERMISSIONS.get(role.value, []),
            "permission_count": len(ROLE_PERMISSIONS.get(role.value, [])),
        })

    return {"status": "success", "roles": roles}
