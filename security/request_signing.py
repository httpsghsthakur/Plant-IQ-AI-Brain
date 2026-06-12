"""
PlantIQ AI Brain — Request Signing & Replay Protection
HMAC request signing for critical operations.
"""
import time
import hmac
import hashlib
import secrets
import logging
import threading
from typing import Dict, Tuple

from fastapi import Request, HTTPException, Depends

import config

logger = logging.getLogger("plantiq.security.signing")

# In-memory nonce store: mapping nonce to expiry timestamp
_seen_nonces: Dict[str, float] = {}
_nonce_lock = threading.Lock()
_last_cleanup = time.time()


def generate_nonce() -> str:
    """Generate a random 32-char hex string."""
    return secrets.token_hex(16)


def _cleanup_nonces(now: float):
    """Remove expired nonces."""
    global _last_cleanup
    if now - _last_cleanup < 60:
        return
        
    _last_cleanup = now
    expired = [n for n, exp in _seen_nonces.items() if exp < now]
    for n in expired:
        _seen_nonces.pop(n, None)


def check_replay(nonce: str, timestamp_str: str) -> bool:
    """
    Returns True if this is a replay attack.
    Checks if nonce was seen before, or if timestamp is outside REPLAY_WINDOW_SECONDS.
    """
    try:
        req_time = float(timestamp_str)
    except (ValueError, TypeError):
        logger.warning("Invalid timestamp format in request signing")
        return True

    now = time.time()
    
    # Check if timestamp is within window
    if abs(now - req_time) > config.REPLAY_WINDOW_SECONDS:
        logger.warning(f"Timestamp outside replay window: {req_time} (now: {now})")
        return True
        
    with _nonce_lock:
        _cleanup_nonces(now)
        
        # Check if nonce was seen before
        if nonce in _seen_nonces:
            logger.warning(f"Replay attack detected! Nonce reused: {nonce}")
            return True
            
        # Store nonce with expiry (now + window)
        _seen_nonces[nonce] = now + config.REPLAY_WINDOW_SECONDS
        
    return False


async def generate_signature(method: str, path: str, timestamp: str, body_bytes: bytes, secret: str) -> str:
    """
    Generate HMAC-SHA256 signature.
    Format: HMAC(secret, method + path + timestamp + SHA256(body))
    """
    if not secret:
        return ""
        
    body_hash = hashlib.sha256(body_bytes).hexdigest()
    msg = f"{method}:{path}:{timestamp}:{body_hash}"
    
    signature = hmac.new(
        secret.encode(),
        msg.encode(),
        hashlib.sha256
    ).hexdigest()
    
    return signature


async def verify_signature(request: Request, secret: str) -> bool:
    """Verify X-Signature header matches computed HMAC."""
    if not secret:
        logger.warning("HMAC_SECRET not configured, bypassing signature verification")
        return True
        
    signature = request.headers.get("X-Signature")
    timestamp = request.headers.get("X-Timestamp")
    
    if not signature or not timestamp:
        return False
        
    # Read body (and make it available for the route later)
    body_bytes = await request.body()
    
    expected_sig = await generate_signature(
        request.method,
        request.url.path,
        timestamp,
        body_bytes,
        secret
    )
    
    return hmac.compare_digest(signature, expected_sig)


async def require_signed_request(request: Request):
    """
    FastAPI Depends() for critical endpoints.
    Verifies HMAC signature, checks replay window, and ensures single-use nonce.
    """
    # Bypass in dev if no secret configured
    if not config.HMAC_SECRET and not config.IS_PRODUCTION:
        return True
        
    signature = request.headers.get("X-Signature")
    timestamp = request.headers.get("X-Timestamp")
    nonce = request.headers.get("X-Nonce")
    
    if not signature or not timestamp or not nonce:
        raise HTTPException(
            status_code=403, 
            detail="Missing required signing headers (X-Signature, X-Timestamp, X-Nonce)"
        )
        
    # 1. Check Replay Attack
    if check_replay(nonce, timestamp):
        raise HTTPException(status_code=403, detail="Invalid or expired request signature (possible replay)")
        
    # 2. Verify HMAC Signature
    is_valid = await verify_signature(request, config.HMAC_SECRET)
    if not is_valid:
        raise HTTPException(status_code=403, detail="Invalid request signature")
        
    return True
