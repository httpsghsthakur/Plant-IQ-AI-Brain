"""
PlantIQ AI Brain — Common API Schemas
Shared Pydantic models for all API responses.
"""
from datetime import datetime
from typing import Any, Generic, List, Optional, TypeVar
from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    message: str
    request_id: Optional[str] = None
    path: Optional[str] = None


class SuccessResponse(BaseModel):
    """Standard success wrapper."""
    status: str = "success"
    data: Any = None
    message: Optional[str] = None
    request_id: Optional[str] = None


class PaginationMeta(BaseModel):
    """Pagination metadata."""
    page: int = 1
    per_page: int = 50
    total: int = 0
    total_pages: int = 0


class PaginatedResponse(BaseModel):
    """Paginated response wrapper."""
    status: str = "success"
    data: List[Any] = []
    pagination: PaginationMeta = PaginationMeta()


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    environment: str
    services: dict = {}
    security: dict = {}
    uptime_seconds: float = 0.0
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class SecurityStatusResponse(BaseModel):
    """Security status for admin health check."""
    jwt_validation: str = "active"
    rbac: str = "active"
    rate_limiting: str = "active"
    tenant_isolation: str = "active"
    audit_logging: str = "active"
    threat_detection: str = "active"
    encryption: str = "active"
    cors_policy: str = "hardened"
    blocked_ips: int = 0
    active_sessions: int = 0
    threat_events_24h: int = 0
