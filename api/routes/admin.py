"""
PlantIQ AI Brain — Admin Routes
System administration, security monitoring, and threat management.
All endpoints require admin:users or admin:system permissions.
"""
import logging
from fastapi import APIRouter, Depends, Request, HTTPException

from security.jwt_validator import get_current_user, CurrentUser
from security.rbac import require_permission
from security.threat_detector import threat_detector
from security.audit import audit_service

logger = logging.getLogger("plantiq.admin")

router = APIRouter(prefix="/api/admin", tags=["Administration"])


@router.get("/security/status")
async def get_security_status(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
    _perm=Depends(require_permission("admin:users")),
):
    """Get current security system status. Admin only."""
    import config

    threat_summary = threat_detector.get_threat_summary()

    return {
        "status": "success",
        "security": {
            "environment": config.ENVIRONMENT,
            "jwt_validation": "active",
            "rbac": "active",
            "rate_limiting": "active" if config.RATE_LIMIT_ENABLED else "disabled",
            "tenant_isolation": "active",
            "audit_logging": "active" if config.AUDIT_ENABLED else "disabled",
            "threat_detection": "active",
            "encryption": "active" if config.ENCRYPTION_MASTER_KEY else "degraded",
            "cors_policy": "hardened",
            "redis": "connected" if config.REDIS_ENABLED else "in-memory",
        },
        "threats": threat_summary,
    }


@router.get("/threats")
async def list_active_threats(
    user: CurrentUser = Depends(get_current_user),
    _perm=Depends(require_permission("admin:users")),
):
    """List all active threat events. Admin only."""
    summary = threat_detector.get_threat_summary()

    return {
        "status": "success",
        "threats": summary,
    }


@router.post("/threats/unblock/{ip_address}")
async def unblock_ip(
    ip_address: str,
    request: Request,
    user: CurrentUser = Depends(get_current_user),
    _perm=Depends(require_permission("admin:system")),
):
    """Manually unblock an IP address. Super Admin only."""
    threat_detector.unblock_ip(ip_address)

    try:
        await audit_service.log_event(
            user_id=user.id,
            nursery_id=user.nursery_id,
            action="admin_action",
            resource_type="threat",
            resource_id=ip_address,
            details={"action": "unblock_ip", "ip": ip_address},
            risk_score=5,
            ip_address=getattr(request.state, "client_ip", "unknown"),
            user_agent=request.headers.get("User-Agent", ""),
            request_id=getattr(request.state, "request_id", None),
        )
    except Exception:
        pass

    return {
        "status": "success",
        "message": f"IP {ip_address} has been unblocked.",
    }


@router.get("/audit/recent")
async def get_recent_audit_logs(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
    _perm=Depends(require_permission("audit:read")),
    limit: int = 50,
):
    """Get recent audit log entries. Admin/Auditor only."""
    import httpx
    import config

    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_ROLE_KEY:
        return {"status": "success", "logs": [], "message": "Audit log storage not configured."}

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{config.SUPABASE_URL}/rest/v1/audit_logs",
                headers={
                    "apikey": config.SUPABASE_SERVICE_ROLE_KEY,
                    "Authorization": f"Bearer {config.SUPABASE_SERVICE_ROLE_KEY}",
                    "Content-Type": "application/json",
                },
                params={
                    "select": "*",
                    "order": "timestamp.desc",
                    "limit": min(limit, 200),
                },
                timeout=10.0,
            )

            if response.status_code == 200:
                return {"status": "success", "logs": response.json()}
            else:
                return {"status": "success", "logs": [], "message": "Audit table not yet created."}

    except Exception as e:
        logger.error(f"Failed to fetch audit logs: {e}")
        return {"status": "success", "logs": [], "message": "Audit log fetch failed."}


@router.get("/models/registry")
async def get_model_registry(
    user: CurrentUser = Depends(get_current_user),
    _perm=Depends(require_permission("admin:users")),
):
    """Get ML model registry status. Admin only."""
    from services.model_service import model_service

    models = {}
    for name, loaded in model_service.load_all().items():
        models[name] = {
            "name": name,
            "loaded": loaded,
            "status": "production" if loaded else "not_loaded",
        }

    return {
        "status": "success",
        "models": models,
        "total_loaded": sum(1 for v in models.values() if v["loaded"]),
        "total_registered": len(models),
    }
