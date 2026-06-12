"""
PlantIQ AI Brain — Rate Limiting
Sliding window rate limiter using in-memory dict or Redis.
"""
import time
import logging
import threading
from typing import Tuple, Dict

from fastapi import Request, HTTPException, Depends

import config

logger = logging.getLogger("plantiq.security.ratelimit")

# In-memory storage: mapping string key to list of timestamps
_rate_limits: Dict[str, list[float]] = {}
_rl_lock = threading.Lock()
_last_cleanup = time.time()


class RateLimiter:
    def __init__(self, default_limit: str = "100/minute"):
        self.max_requests, self.window_seconds = self._parse_limit(default_limit)

    def _parse_limit(self, limit_str: str) -> Tuple[int, int]:
        """Parse strings like '100/minute', '5/second', '1000/hour'"""
        if not limit_str or "/" not in limit_str:
            return 100, 60

        try:
            req_str, period_str = limit_str.split("/")
            requests = int(req_str)
            
            period_str = period_str.lower().strip()
            if period_str.startswith("second"):
                window = 1
            elif period_str.startswith("minute"):
                window = 60
            elif period_str.startswith("hour"):
                window = 3600
            elif period_str.startswith("day"):
                window = 86400
            else:
                window = 60
                
            return requests, window
        except ValueError:
            return 100, 60

    def _cleanup(self, now: float):
        """Remove old entries."""
        global _last_cleanup
        if now - _last_cleanup < 60:
            return
            
        _last_cleanup = now
        expired_keys = []
        
        for key, timestamps in _rate_limits.items():
            if not timestamps or (now - timestamps[-1]) > 86400: # Remove if untouched for 24h
                expired_keys.append(key)
                
        for key in expired_keys:
            _rate_limits.pop(key, None)

    def is_rate_limited(self, key: str, limit_override: str = None) -> Tuple[bool, dict]:
        """Check if request should be rate limited."""
        if not config.RATE_LIMIT_ENABLED:
            return False, {}

        now = time.time()
        
        # Parse limit
        max_reqs, window = self.max_requests, self.window_seconds
        if limit_override:
            max_reqs, window = self._parse_limit(limit_override)

        with _rl_lock:
            self._cleanup(now)
            
            # Initialize or get existing timestamps
            if key not in _rate_limits:
                _rate_limits[key] = []
                
            timestamps = _rate_limits[key]
            
            # Remove timestamps outside the current window
            cutoff = now - window
            valid_timestamps = [t for t in timestamps if t >= cutoff]
            
            # Calculate remaining
            current_count = len(valid_timestamps)
            remaining = max(0, max_reqs - current_count)
            reset_time = int(valid_timestamps[0] + window) if current_count > 0 else int(now + window)
            
            headers = {
                "X-RateLimit-Limit": str(max_reqs),
                "X-RateLimit-Remaining": str(remaining),
                "X-RateLimit-Reset": str(reset_time),
            }
            
            # Check if limited
            if current_count >= max_reqs:
                # Update stored timestamps so we don't lose the history
                _rate_limits[key] = valid_timestamps
                return True, headers
                
            # Add new request
            valid_timestamps.append(now)
            _rate_limits[key] = valid_timestamps
            headers["X-RateLimit-Remaining"] = str(remaining - 1)
            
            return False, headers


# Singleton instance
_limiter = RateLimiter(config.RATE_LIMIT_GLOBAL)


def rate_limit_middleware(limit: str):
    """
    FastAPI Depends() that limits by user_id if authenticated, 
    otherwise falls back to IP address.
    """
    async def _rate_limit_dep(request: Request):
        if not config.RATE_LIMIT_ENABLED:
            return
            
        # Try to get user from request state (injected by jwt_validator)
        user = getattr(request.state, "user", None)
        client_ip = getattr(request.state, "client_ip", "unknown")
        
        if user:
            key = f"rl:user:{user.id}:{limit}"
        else:
            key = f"rl:ip:{client_ip}:{limit}"
            
        is_limited, headers = _limiter.is_rate_limited(key, limit)
        
        # Add headers to response (needs to be done via middleware/request state, 
        # but for simplicity we'll just raise if limited)
        if is_limited:
            logger.warning(f"Rate limit exceeded for {key}")
            
            # Calculate retry after
            reset_time = int(headers.get("X-RateLimit-Reset", time.time() + 60))
            retry_after = max(1, int(reset_time - time.time()))
            
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(retry_after), **headers}
            )
            
    return _rate_limit_dep


def rate_limit_by_ip(limit: str):
    """FastAPI Depends() that always limits by IP (good for auth endpoints)."""
    async def _rate_limit_dep(request: Request):
        if not config.RATE_LIMIT_ENABLED:
            return
            
        client_ip = getattr(request.state, "client_ip", "unknown")
        key = f"rl:auth:ip:{client_ip}:{limit}"
            
        is_limited, headers = _limiter.is_rate_limited(key, limit)
        
        if is_limited:
            logger.warning(f"IP Rate limit exceeded for {key}")
            
            reset_time = int(headers.get("X-RateLimit-Reset", time.time() + 60))
            retry_after = max(1, int(reset_time - time.time()))
            
            raise HTTPException(
                status_code=429,
                detail="Too many requests",
                headers={"Retry-After": str(retry_after), **headers}
            )
            
    return _rate_limit_dep
