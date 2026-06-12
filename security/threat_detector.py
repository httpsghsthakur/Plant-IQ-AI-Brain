"""
PlantIQ AI Brain — Real-Time Threat Detection Engine
Enterprise Security Architecture

Provides in-memory sliding window counters for:
- Brute force login detection per IP
- Credential stuffing detection (multiple users from same IP)
- Anomalous request rate detection
- Automatic IP blocking and unblocking with TTL
"""

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import config

logger = logging.getLogger("plantiq.security.threat_detector")


@dataclass
class _IPRecord:
    """Internal tracking record for a single IP address."""

    failed_logins: list[float] = field(default_factory=list)
    request_timestamps: list[float] = field(default_factory=list)
    user_attempts: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    blocked_until: Optional[float] = None


class ThreatDetector:
    """
    Real-time threat detection engine using in-memory sliding window counters.

    Tracks failed login attempts, request rates, and user attempt patterns
    per IP address to detect brute force, credential stuffing, and anomalous
    traffic. Thread-safe via threading.Lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, _IPRecord] = defaultdict(_IPRecord)
        self._manually_blocked: set[str] = set()

        # Load thresholds from config
        self._brute_force_max: int = config.BRUTE_FORCE_MAX_ATTEMPTS
        self._brute_force_window: int = config.BRUTE_FORCE_WINDOW_MINUTES
        self._lockout_duration: int = config.BRUTE_FORCE_LOCKOUT_MINUTES
        self._rate_threshold: int = config.SUSPICIOUS_REQUEST_THRESHOLD

        # Credential stuffing: flag if more than this many distinct users
        # attempt login from the same IP within the brute force window
        self._credential_stuffing_user_threshold: int = 3

        logger.info(
            "ThreatDetector initialized — brute_force_max=%d, window=%dm, "
            "lockout=%dm, rate_threshold=%d/min",
            self._brute_force_max,
            self._brute_force_window,
            self._lockout_duration,
            self._rate_threshold,
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    def _now(self) -> float:
        return time.time()

    def _cutoff(self, window_minutes: int) -> float:
        return self._now() - (window_minutes * 60)

    def _prune_timestamps(self, timestamps: list[float], cutoff: float) -> list[float]:
        """Return only timestamps newer than cutoff."""
        return [t for t in timestamps if t > cutoff]

    def _get_record(self, ip: str) -> _IPRecord:
        """Get or create an IP record. Caller MUST hold self._lock."""
        return self._records[ip]

    def _cleanup_record(self, record: _IPRecord) -> None:
        """Remove stale data from a record. Caller MUST hold self._lock."""
        window_cutoff = self._cutoff(self._brute_force_window)
        rate_cutoff = self._cutoff(1)  # 1-minute window for rate limiting

        record.failed_logins = self._prune_timestamps(record.failed_logins, window_cutoff)
        record.request_timestamps = self._prune_timestamps(record.request_timestamps, rate_cutoff)

        stale_users: list[str] = []
        for user_id, ts_list in record.user_attempts.items():
            pruned = self._prune_timestamps(ts_list, window_cutoff)
            if pruned:
                record.user_attempts[user_id] = pruned
            else:
                stale_users.append(user_id)
        for uid in stale_users:
            del record.user_attempts[uid]

    # ── Recording ─────────────────────────────────────────────────────────

    def record_failed_login(self, ip: str) -> None:
        """Record a failed login attempt from an IP address."""
        with self._lock:
            record = self._get_record(ip)
            record.failed_logins.append(self._now())
            self._cleanup_record(record)

            count = len(record.failed_logins)
            logger.warning(
                "Failed login recorded — ip=%s, count_in_window=%d/%d",
                ip,
                count,
                self._brute_force_max,
            )

            if count >= self._brute_force_max:
                lockout_until = self._now() + (self._lockout_duration * 60)
                record.blocked_until = lockout_until
                logger.critical(
                    "BRUTE FORCE DETECTED — ip=%s blocked for %d minutes "
                    "(attempts=%d)",
                    ip,
                    self._lockout_duration,
                    count,
                )

    def record_request(self, ip: str) -> None:
        """Record an incoming request from an IP address."""
        with self._lock:
            record = self._get_record(ip)
            record.request_timestamps.append(self._now())
            self._cleanup_record(record)

    def record_user_attempt(self, ip: str, user_id: str) -> None:
        """Record a login attempt for a specific user from an IP address."""
        with self._lock:
            record = self._get_record(ip)
            record.user_attempts[user_id].append(self._now())
            self._cleanup_record(record)

            distinct_users = len(record.user_attempts)
            if distinct_users >= self._credential_stuffing_user_threshold:
                logger.critical(
                    "CREDENTIAL STUFFING SUSPECTED — ip=%s, distinct_users=%d, "
                    "users=%s",
                    ip,
                    distinct_users,
                    list(record.user_attempts.keys()),
                )

    # ── Detection ─────────────────────────────────────────────────────────

    def is_ip_blocked(self, ip: str) -> bool:
        """
        Check whether an IP is currently blocked.

        An IP is blocked if:
        - It was manually blocked via unblock/block admin action, OR
        - It exceeded BRUTE_FORCE_MAX_ATTEMPTS within BRUTE_FORCE_WINDOW_MINUTES
          and the lockout period has not yet expired.
        """
        with self._lock:
            if ip in self._manually_blocked:
                return True

            record = self._records.get(ip)
            if record is None:
                return False

            if record.blocked_until is not None:
                if self._now() < record.blocked_until:
                    return True
                # Lockout expired — clear it
                record.blocked_until = None
                record.failed_logins.clear()
                logger.info("Lockout expired — ip=%s unblocked automatically", ip)

            return False

    def detect_brute_force(self, ip: str) -> bool:
        """Check if the IP is currently engaged in a brute force attack."""
        with self._lock:
            record = self._records.get(ip)
            if record is None:
                return False

            self._cleanup_record(record)
            is_brute = len(record.failed_logins) >= self._brute_force_max
            if is_brute:
                logger.warning("Brute force check positive — ip=%s", ip)
            return is_brute

    def detect_credential_stuffing(self, ip: str) -> bool:
        """
        Check if an IP is attempting credential stuffing.

        Credential stuffing is indicated by login attempts for multiple
        distinct user accounts from the same IP within the detection window.
        """
        with self._lock:
            record = self._records.get(ip)
            if record is None:
                return False

            self._cleanup_record(record)
            distinct_users = len(record.user_attempts)
            is_stuffing = distinct_users >= self._credential_stuffing_user_threshold
            if is_stuffing:
                logger.warning(
                    "Credential stuffing check positive — ip=%s, distinct_users=%d",
                    ip,
                    distinct_users,
                )
            return is_stuffing

    def detect_anomalous_rate(self, ip: str) -> bool:
        """
        Check if an IP is sending requests above the suspicious threshold.

        Uses a 1-minute sliding window to count requests.
        """
        with self._lock:
            record = self._records.get(ip)
            if record is None:
                return False

            self._cleanup_record(record)
            request_count = len(record.request_timestamps)
            is_anomalous = request_count > self._rate_threshold
            if is_anomalous:
                logger.warning(
                    "Anomalous request rate — ip=%s, requests_per_minute=%d, "
                    "threshold=%d",
                    ip,
                    request_count,
                    self._rate_threshold,
                )
            return is_anomalous

    # ── Admin Controls ────────────────────────────────────────────────────

    def unblock_ip(self, ip: str) -> None:
        """Manually unblock an IP address (admin action)."""
        with self._lock:
            self._manually_blocked.discard(ip)

            record = self._records.get(ip)
            if record is not None:
                record.blocked_until = None
                record.failed_logins.clear()

            logger.info("IP manually unblocked by admin — ip=%s", ip)

    def block_ip(self, ip: str) -> None:
        """Manually block an IP address (admin action)."""
        with self._lock:
            self._manually_blocked.add(ip)
            logger.warning("IP manually blocked by admin — ip=%s", ip)

    # ── Reporting ─────────────────────────────────────────────────────────

    def get_threat_summary(self) -> dict:
        """
        Return a summary of current threat landscape.

        Returns dict with:
        - blocked_ips_count: total currently blocked IPs
        - blocked_ips: list of blocked IP strings
        - manually_blocked_ips: list of admin-blocked IPs
        - active_threats: dict of IPs with active threat indicators
        - total_tracked_ips: number of IPs currently tracked
        """
        with self._lock:
            now = self._now()
            blocked_ips: list[str] = list(self._manually_blocked)
            active_threats: dict[str, dict] = {}

            for ip, record in self._records.items():
                self._cleanup_record(record)

                is_blocked = (
                    ip in self._manually_blocked
                    or (record.blocked_until is not None and now < record.blocked_until)
                )

                if is_blocked and ip not in blocked_ips:
                    blocked_ips.append(ip)

                threats: dict[str, object] = {}
                failed_count = len(record.failed_logins)
                if failed_count > 0:
                    threats["failed_logins"] = failed_count
                if len(record.user_attempts) >= self._credential_stuffing_user_threshold:
                    threats["credential_stuffing"] = True
                    threats["distinct_users"] = len(record.user_attempts)
                if len(record.request_timestamps) > self._rate_threshold:
                    threats["anomalous_rate"] = True
                    threats["requests_per_minute"] = len(record.request_timestamps)
                if is_blocked:
                    remaining = 0.0
                    if record.blocked_until is not None:
                        remaining = max(0.0, record.blocked_until - now)
                    threats["blocked"] = True
                    threats["lockout_remaining_seconds"] = round(remaining, 1)

                if threats:
                    active_threats[ip] = threats

            return {
                "blocked_ips_count": len(blocked_ips),
                "blocked_ips": blocked_ips,
                "manually_blocked_ips": list(self._manually_blocked),
                "active_threats": active_threats,
                "active_threat_count": len(active_threats),
                "total_tracked_ips": len(self._records),
            }

    def cleanup_stale_records(self) -> int:
        """
        Remove IP records that have no recent activity.

        Returns the number of records removed. Intended to be called
        periodically (e.g. via a background task) to prevent unbounded
        memory growth.
        """
        with self._lock:
            now = self._now()
            stale_ips: list[str] = []

            for ip, record in self._records.items():
                if ip in self._manually_blocked:
                    continue

                self._cleanup_record(record)

                has_activity = (
                    record.failed_logins
                    or record.request_timestamps
                    or record.user_attempts
                )
                is_locked = (
                    record.blocked_until is not None and now < record.blocked_until
                )

                if not has_activity and not is_locked:
                    stale_ips.append(ip)

            for ip in stale_ips:
                del self._records[ip]

            if stale_ips:
                logger.info("Cleaned up %d stale IP records", len(stale_ips))

            return len(stale_ips)


# ── Module-level singleton ────────────────────────────────────────────────
threat_detector = ThreatDetector()
