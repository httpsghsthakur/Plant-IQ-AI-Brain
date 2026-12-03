"""
PlantIQ AI Brain — Immutable Audit Logging Service
Writes security-critical events to Supabase 'audit_logs' table.
All writes use the service role key to bypass RLS and are fire-and-forget.
"""
import asyncio
import logging
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import httpx

from config import SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, AUDIT_ENABLED, AUDIT_LOG_TABLE

logger = logging.getLogger("plantiq.security.audit")


class AuditAction(str, Enum):
    """Enumeration of auditable action types."""
    LOGIN = "login"
    LOGOUT = "logout"
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    PREDICT = "predict"
    ADMIN_ACTION = "admin_action"
    FAILED_LOGIN = "failed_login"
    PERMISSION_DENIED = "permission_denied"
    THREAT_DETECTED = "threat_detected"


class AuditService:
    """
    Enterprise-grade immutable audit logging service.

    Writes audit events to the Supabase 'audit_logs' table via the REST API
    using the service role key (bypasses Row Level Security). All writes are
    dispatched as fire-and-forget async tasks to avoid blocking the request
    path. Failures are logged but never propagate to the caller.
    """

    def __init__(self) -> None:
        self._enabled: bool = AUDIT_ENABLED
        self._supabase_url: str = SUPABASE_URL
        self._service_role_key: str = SUPABASE_SERVICE_ROLE_KEY
        self._table: str = AUDIT_LOG_TABLE
        self._client: Optional[httpx.AsyncClient] = None

        if not self._supabase_url or not self._service_role_key:
            logger.warning(
                "Audit logging is disabled: SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not configured."
            )
            self._enabled = False

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazy-initialise a shared httpx.AsyncClient for connection pooling."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._supabase_url,
                headers={
                    "apikey": self._service_role_key,
                    "Authorization": f"Bearer {self._service_role_key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
                timeout=httpx.Timeout(10.0, connect=5.0),
            )
        return self._client

    async def _write_log(self, record: dict[str, Any]) -> None:
        """
        Persist a single audit record to the Supabase REST API.

        This method is designed to be called via asyncio.create_task so that
        failures here never block or crash the originating HTTP request.
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/rest/v1/{self._table}",
                json=record,
            )
            if response.status_code not in (200, 201):
                logger.error(
                    "Audit log write failed — HTTP %s: %s",
                    response.status_code,
                    response.text[:500],
                )
        except httpx.TimeoutException:
            logger.error(
                "Audit log write timed out for action=%s, user=%s",
                record.get("action"),
                record.get("user_id"),
            )
        except httpx.HTTPError as exc:
            logger.error(
                "Audit log write HTTP error for action=%s: %s",
                record.get("action"),
                str(exc),
            )
        except Exception as exc:  # noqa: BLE001 — intentionally broad to guarantee fire-and-forget
            logger.error(
                "Unexpected error writing audit log for action=%s: %s",
                record.get("action"),
                str(exc),
            )

    # ── Primary API ──────────────────────────────────────────────────────

    async def log_event(
        self,
        user_id: Optional[str],
        nursery_id: Optional[str],
        action: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
        risk_score: float = 0.0,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """
        Log an auditable event. The write is dispatched as a background task
        so this call returns immediately.

        Parameters
        ----------
        user_id : str | None
            The UUID of the acting user (None for anonymous/system events).
        nursery_id : str | None
            The nursery tenant scope, if applicable.
        action : str
            One of the AuditAction enum values.
        resource_type : str | None
            Logical resource (e.g. "plant", "zone", "worker").
        resource_id : str | None
            Primary key of the affected resource.
        details : dict | None
            Arbitrary JSON-serialisable context.
        risk_score : float
            Numeric risk indicator (0.0 = benign, 1.0 = critical).
        ip_address : str | None
            Originating client IP.
        user_agent : str | None
            Originating User-Agent header value.
        request_id : str | None
            Correlation / trace ID for the originating request.
        """
        if not self._enabled:
            return

        record: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "nursery_id": nursery_id,
            "action": action,
            "resource_type": resource_type or "system",
            "resource_id": resource_id,
            "details": details or {},
            "risk_score": int(round(risk_score)),
            "ip_address": ip_address,
            "user_agent": user_agent,
            "request_id": request_id,
        }

        # Fire-and-forget — never block the request path
        asyncio.create_task(self._write_log(record))
        logger.debug(
            "Audit event queued: action=%s user=%s resource=%s/%s",
            action,
            user_id,
            resource_type,
            resource_id,
        )

    # ── Convenience helpers ──────────────────────────────────────────────

    async def log_auth_event(
        self,
        user_id: Optional[str],
        action: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        success: bool = True,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Log an authentication-related event (login, logout, failed_login)."""
        merged_details = {
            "success": success,
            **(details or {}),
        }
        risk_score = 0.0 if success else 0.6
        if action == AuditAction.FAILED_LOGIN:
            risk_score = 0.8

        await self.log_event(
            user_id=user_id,
            nursery_id=None,
            action=action,
            resource_type="auth",
            resource_id=None,
            details=merged_details,
            risk_score=risk_score,
            ip_address=ip_address,
            user_agent=user_agent,
        )

    async def log_data_access(
        self,
        user_id: str,
        nursery_id: Optional[str],
        resource_type: str,
        resource_id: Optional[str],
        action: str,
        request_id: Optional[str] = None,
    ) -> None:
        """Log a data-plane CRUD event (create, read, update, delete)."""
        await self.log_event(
            user_id=user_id,
            nursery_id=nursery_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            risk_score=0.1 if action in (AuditAction.CREATE, AuditAction.UPDATE) else 0.0,
            request_id=request_id,
        )

    async def log_threat(
        self,
        user_id: Optional[str],
        ip_address: Optional[str],
        details: dict[str, Any],
        risk_score: float = 1.0,
        request_id: Optional[str] = None,
    ) -> None:
        """Log a detected security threat."""
        await self.log_event(
            user_id=user_id,
            nursery_id=None,
            action=AuditAction.THREAT_DETECTED,
            resource_type="threat",
            details=details,
            risk_score=risk_score,
            ip_address=ip_address,
            request_id=request_id,
        )

    async def close(self) -> None:
        """Gracefully close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            logger.info("Audit service HTTP client closed.")


# ── Singleton instance ───────────────────────────────────────────────────
audit_service = AuditService()
