"""
PlantIQ AI Brain — Input Sanitization
Validation and protection against injection attacks.
"""
import re
import uuid
import logging
from typing import Callable, Optional
from urllib.parse import urlparse
import ipaddress

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("plantiq.security.input")

# Common SQL injection patterns
SQL_PATTERNS = [
    r"(\b(SELECT|UPDATE|DELETE|INSERT|DROP|ALTER|CREATE|TRUNCATE|UNION|EXEC|EXECUTE)\b)",
    r"(--)",
    r"(;)",
    r"(\bOR\b\s+\d+\s*=\s*\d+)",  # OR 1=1
    r"('='')",
    r"(\/\*.*\*\/)",  # block comments
]
SQL_REGEX = re.compile("|".join(SQL_PATTERNS), re.IGNORECASE)

# Common XSS patterns
XSS_PATTERNS = [
    r"(<script\b[^>]*>.*?</script>)",
    r"(javascript:)",
    r"(onerror\s*=)",
    r"(onload\s*=)",
    r"(eval\()",
    r"(<img\b[^>]*>)",
]
XSS_REGEX = re.compile("|".join(XSS_PATTERNS), re.IGNORECASE)

# Path traversal patterns
PATH_TRAVERSAL_PATTERNS = [
    r"(\.\./)",
    r"(\.\.\\)",
    r"(%2e%2e%2f)",
    r"(%2e%2e/)",
    r"(\x00)",  # Null byte
]
PATH_TRAVERSAL_REGEX = re.compile("|".join(PATH_TRAVERSAL_PATTERNS), re.IGNORECASE)

# Shell/Command injection patterns
CMD_INJECTION_PATTERNS = [
    r"(\||&|;|`|\$|\n|<|>)",
    r"(\b(bash|sh|cmd|powershell|wget|curl|nc|netcat|ping)\b)",
]
CMD_INJECTION_REGEX = re.compile("|".join(CMD_INJECTION_PATTERNS), re.IGNORECASE)


def sanitize_string(value: str, max_length: int = 1000) -> str:
    """Strip control chars, limit length, strip leading/trailing whitespace."""
    if not isinstance(value, str):
        return value
    
    # Remove control characters (except common whitespace)
    # Using a simple printable char filter
    cleaned = "".join(ch for ch in value if ch.isprintable() or ch in ('\n', '\r', '\t'))
    
    return cleaned.strip()[:max_length]


def detect_sql_injection(value: str) -> bool:
    """Check for common SQL injection patterns."""
    if not isinstance(value, str):
        return False
    return bool(SQL_REGEX.search(value))


def detect_xss(value: str) -> bool:
    """Check for cross-site scripting patterns."""
    if not isinstance(value, str):
        return False
    return bool(XSS_REGEX.search(value))


def detect_path_traversal(value: str) -> bool:
    """Check for path traversal patterns."""
    if not isinstance(value, str):
        return False
    return bool(PATH_TRAVERSAL_REGEX.search(value))


def detect_command_injection(value: str) -> bool:
    """Check for shell metacharacters."""
    if not isinstance(value, str):
        return False
    return bool(CMD_INJECTION_REGEX.search(value))


def detect_ssrf(url: str) -> bool:
    """Check for internal IPs to prevent SSRF."""
    if not isinstance(url, str):
        return False
    
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
        if not hostname:
            return False

        # Check explicitly blocked hostnames
        if hostname.lower() in ("localhost", "local", "metadata.google.internal", "169.254.169.254"):
            return True

        # Try to parse as IP and check if it's private
        try:
            ip = ipaddress.ip_address(hostname)
            return ip.is_private or ip.is_loopback or ip.is_unspecified
        except ValueError:
            # Not an IP address
            return False
            
    except Exception:
        # If parsing fails, be safe and reject
        return True


def validate_uuid(value: str) -> bool:
    """Verify it's a valid UUID v4."""
    try:
        uuid_obj = uuid.UUID(str(value), version=4)
        return str(uuid_obj) == str(value)
    except ValueError:
        return False


def sanitize_filename(filename: str) -> str:
    """Remove path separators, null bytes, special chars."""
    if not isinstance(filename, str):
        return ""
        
    # Replace anything that isn't alphanumeric, dash, dot, or underscore with underscore
    safe = re.sub(r'[^a-zA-Z0-9.\-_]', '_', filename)
    
    # Strip leading/trailing dots and spaces
    safe = safe.strip('. ')
    
    # Limit length
    return safe[:255]


class InputSanitizationMiddleware(BaseHTTPMiddleware):
    """
    Middleware that checks all query params for injection patterns.
    Note: Cannot easily check JSON body in middleware without consuming it.
    Body validation should be handled by Pydantic models.
    """

    async def dispatch(self, request: Request, call_next: Callable):
        # 1. Check Query Params
        for key, value in request.query_params.items():
            if not isinstance(value, str):
                continue
                
            if detect_sql_injection(value) or \
               detect_xss(value) or \
               detect_path_traversal(value) or \
               detect_command_injection(value):
                
                client_ip = getattr(request.state, "client_ip", "unknown")
                logger.warning(
                    f"Malicious input detected in query param '{key}' "
                    f"from IP {client_ip}. Value: {value[:50]}..."
                )
                
                return JSONResponse(
                    status_code=400,
                    content={"error": "Bad Request", "message": "Malicious input detected."}
                )

        # Proceed to next middleware/route
        response = await call_next(request)
        return response
