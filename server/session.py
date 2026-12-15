"""Per-driver session state.

Every client sends a session_id. Calibration, the rule-based counter and the
model's sliding window live in a DriverSession object for that id only, so
two drivers connected at the same time never share a baseline or a buffer.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from model import SEQ_LEN

EAR_MULT = 0.75          # closed-eye threshold = 0.75 x personal baseline
CALIB_SECONDS = 2.0
MICROSLEEP_SECONDS = 0.8
SMOOTHING_WINDOW = 9


@dataclass
class DriverSession:
    fps: float
    calib_values: list[float] = field(default_factory=list)
    ear_base: float | None = None
    ear_threshold: float | None = None
    closed_counter: int = 0
    features: deque = field(default_factory=lambda: deque(maxlen=SEQ_LEN))
    predictions: deque = field(default_factory=lambda: deque(maxlen=SMOOTHING_WINDOW))
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def calib_frames(self) -> int:
        return max(20, int(CALIB_SECONDS * self.fps))

    @property
    def microsleep_frames(self) -> int:
        return max(3, int(MICROSLEEP_SECONDS * self.fps))

    def add_calibration(self, true_ear: float) -> bool:
        """Store one calibration sample. Returns True once calibration is complete."""
        self.calib_values.append(true_ear)
        if len(self.calib_values) >= self.calib_frames:
            self.calib_values.sort()
            mid = len(self.calib_values) // 2
            vals = self.calib_values
            self.ear_base = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
            self.ear_threshold = self.ear_base * EAR_MULT
            return True
        return False

    def update_closed_counter(self, true_ear: float) -> bool:
        """Hysteresis counter: +1 when closed, -2 when open. True = microsleep."""
        if true_ear < self.ear_threshold:
            self.closed_counter += 1
        else:
            self.closed_counter = max(0, self.closed_counter - 2)
        return self.closed_counter >= self.microsleep_frames


class SessionStore:
    """Thread-safe in-memory store with idle expiry and a size cap."""

    def __init__(self, ttl_seconds: float = 600.0, max_sessions: int = 1000) -> None:
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, DriverSession] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str, fps: float) -> DriverSession:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(session_id)
            if session is None:
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)   # drop least recently used
                session = DriverSession(fps=fps)
                self._sessions[session_id] = session
            else:
                self._sessions.move_to_end(session_id)
            session.last_seen = now
            return session

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _evict_expired(self, now: float) -> None:
        expired = [sid for sid, s in self._sessions.items() if now - s.last_seen > self.ttl]
        for sid in expired:
            del self._sessions[sid]
