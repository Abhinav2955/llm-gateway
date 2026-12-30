"""Resilience primitives: circuit breaker, latency stats (for adaptive hedging), retry budget."""
from __future__ import annotations

import time
from collections import deque

CLOSED, HALF_OPEN, OPEN = "closed", "half_open", "open"


class CircuitBreaker:
    def __init__(self, failures: int, window_s: float, cooldown_s: float, clock=time.monotonic):
        self.threshold, self.window, self.cooldown, self.clock = failures, window_s, cooldown_s, clock
        self.state = CLOSED
        self._fails: deque[float] = deque()
        self._opened_at = 0.0
        self._probe = False
        self._cooldown_override: float | None = None
        self.last_retry_after: float | None = None  # most recent Retry-After seen (for observability)

    @property
    def _cooldown(self) -> float:
        return self._cooldown_override or self.cooldown

    def retry_in(self) -> float:
        """Seconds until an open breaker will let a probe through (0 if not open)."""
        return max(0.0, self._cooldown - (self.clock() - self._opened_at)) if self.state == OPEN else 0.0

    def allow(self) -> bool:
        if self.state == CLOSED:
            return True
        if self.state == OPEN:
            if self.clock() - self._opened_at >= self._cooldown:
                self.state, self._probe = HALF_OPEN, True
                return True
            return False
        if self._probe:  # half-open: exactly one probe at a time
            return False
        self._probe = True
        return True

    def success(self) -> None:
        if self.state == OPEN:  # late result from a call that started before the breaker opened: must not shorten the block
            return
        if self.state == HALF_OPEN:
            self.state = CLOSED
        self._probe = False
        self._cooldown_override = None
        self._fails.clear()

    def failure(self, retry_after: float | None = None) -> None:
        """retry_after (seconds, e.g. from a 429's Retry-After) opens the breaker immediately for that long (capped at 15 min)."""
        now = self.clock()
        self._probe = False
        if retry_after:
            self.last_retry_after = retry_after
            self.state, self._opened_at, self._cooldown_override = OPEN, now, min(max(retry_after, 1.0), 900.0)
            return
        if self.state == HALF_OPEN:
            self.state, self._opened_at = OPEN, now
            return
        self._fails.append(now)
        while self._fails and now - self._fails[0] > self.window:
            self._fails.popleft()
        if len(self._fails) >= self.threshold:
            self.state, self._opened_at = OPEN, now

    def release(self) -> None:
        """Attempt was cancelled (e.g. lost a hedge race): neither success nor failure."""
        self._probe = False

    @property
    def gauge(self) -> int:
        return {CLOSED: 0, HALF_OPEN: 1, OPEN: 2}[self.state]


class LatencyStats:
    def __init__(self, maxlen: int = 200):
        self.samples: deque[float] = deque(maxlen=maxlen)

    def add(self, ms: float) -> None:
        self.samples.append(ms)

    def __len__(self) -> int:
        return len(self.samples)

    def pct(self, q: float) -> float | None:
        if not self.samples:
            return None
        s = sorted(self.samples)
        return s[min(len(s) - 1, int(q * len(s)))]


class RetryBudget:
    """Retries/hedges may not exceed `ratio` of recent traffic (+ a small floor), preventing retry storms."""

    def __init__(self, ratio: float, window_s: float = 60.0, floor: int = 3, clock=time.monotonic):
        self.ratio, self.window, self.floor, self.clock = ratio, window_s, floor, clock
        self._reqs: deque[float] = deque()
        self._retries: deque[float] = deque()

    def _prune(self) -> None:
        now = self.clock()
        for d in (self._reqs, self._retries):
            while d and now - d[0] > self.window:
                d.popleft()

    def note_request(self) -> None:
        self._reqs.append(self.clock())

    def can_retry(self) -> bool:
        self._prune()
        return len(self._retries) < self.ratio * len(self._reqs) + self.floor

    def note_retry(self) -> None:
        self._retries.append(self.clock())
