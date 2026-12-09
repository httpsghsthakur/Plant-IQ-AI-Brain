"""
PlantIQ AI Brain — API Middleware (Enterprise Security)
CORS hardening, HTTP security headers, request logging, error sanitization.
"""
import time
import uuid
import logging
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from security.input_sanitizer import InputSanitizationMiddleware
import config

logger = logging.getLogger("plantiq")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to every response."""

    async def dispatch(self, request: Request, call_next: Callable):
        response = await call_next(request)

        # ─── Security Headers ────────────────────────────────────────
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"

        if config.IS_PRODUCTION:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains; preload"
            )
            response.headers["Content-Security-Policy"] = "default-src 'self'"

        return response


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Inject request ID and track timing for every request."""

    async def dispatch(self, request: Request, call_next: Callable):
        # Generate or use provided request ID
        request_id = request.headers.get(config.REQUEST_ID_HEADER) or str(uuid.uuid4())
        request.state.request_id = request_id
        request.state.start_time = time.perf_counter()

        # Extract client IP (handle proxies)
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            request.state.client_ip = forwarded.split(",")[0].strip()
        else:
            request.state.client_ip = request.client.host if request.client else "unknown"

        response = await call_next(request)

        # Add request ID and Server-Timing telemetry
        elapsed = time.perf_counter() - request.state.start_time
        elapsed_ms = elapsed * 1000.0
        response.headers[config.REQUEST_ID_HEADER] = request_id
        response.headers["X-Response-Time"] = f"{elapsed:.3f}s"
        existing_timing = response.headers.get("Server-Timing")
        app_timing = f"app;dur={elapsed_ms:.1f}"
        response.headers["Server-Timing"] = f"{existing_timing}, {app_timing}" if existing_timing else app_timing

        log_msg = (
            f"{request.method} {request.url.path} -> {response.status_code} "
            f"({elapsed_ms:.1f}ms) [IP:{request.state.client_ip}] [RID:{request_id[:8]}]"
        )
        if elapsed_ms > 300.0:
            logger.warning(f"SLOW_API {log_msg}")
        else:
            logger.info(log_msg)

        return response


def setup_middleware(app: FastAPI):
    """Configure all middleware for the FastAPI app."""

    # ─── CORS (Hardened) ─────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-Device-Fingerprint",
            "X-Signature",
            "X-Timestamp",
            "X-Nonce",
        ],
        expose_headers=[
            "X-Request-ID",
            "X-Response-Time",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
        max_age=600,  # Preflight cache: 10 minutes
    )

    # ─── Security Headers ────────────────────────────────────────────
    app.add_middleware(SecurityHeadersMiddleware)
    
    # ─── Input Sanitization ──────────────────────────────────────────
    app.add_middleware(InputSanitizationMiddleware)

    # ─── Request Context (ID, timing, IP) ────────────────────────────
    app.add_middleware(RequestContextMiddleware)

    # ─── Global Error Handler (Sanitized) ────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", "unknown")

        # Always log the full error server-side
        logger.error(
            f"Unhandled error: {exc} [RID:{request_id}] [PATH:{request.url.path}]",
            exc_info=True,
        )

        # Never expose internal details in production
        if config.IS_PRODUCTION:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "request_id": request_id,
                    "message": "An unexpected error occurred. Please try again later.",
                },
            )
        else:
            # Development mode: include error type and message (but not full traceback)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "request_id": request_id,
                    "detail": f"{type(exc).__name__}: {str(exc)}",
                    "path": str(request.url.path),
                },
            )
