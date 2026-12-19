"""Frame data models and bounded buffering strategies.

Implements:
- LatestFrameBuffer: capacity-1 mailbox that overwrites stale unprocessed frames.
- SnapshotRingBuffer: small fixed-size ring buffer for event-linked context frames.
- FIFOFrameBuffer: Baseline A queue (used strictly for comparative benchmarking).
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScreenFrame:
    """Immutable-by-convention captured screen frame with metadata."""

    frame_id: int
    timestamp: float          # Monotonic time (time.perf_counter)
    wall_time: float          # Unix wall clock (time.time)
    width: int
    height: int
    # Raw bytes in RGB row-major format OR numpy ndarray when numpy/cv2 is used.
    image: Any
    active_window: str = ""
    backend: str = "unknown"
    # Optional compact grayscale thumbnail (list[int] or bytes of length tw*th) for fast diffing.
    thumbnail: bytes | None = None
    thumb_width: int = 0
    thumb_height: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def age(self, now: float | None = None) -> float:
        """Return frame age in seconds using monotonic clock."""
        ref = time.perf_counter() if now is None else now
        return max(0.0, ref - self.timestamp)


class LatestFrameBuffer:
    """Thread-safe capacity-one mailbox retaining only the newest screen frame.

    When a producer pushes a frame before the consumer retrieves the previous
    one, the older unprocessed frame is overwritten and counted as dropped.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._latest: ScreenFrame | None = None
        self._pushed_count = 0
        self._overwritten_count = 0
        self._consumed_count = 0
        self._last_read_frame_id = -1

    def push(self, frame: ScreenFrame) -> bool:
        """Store frame as latest. Returns True if an older unprocessed frame was overwritten."""
        with self._not_empty:
            overwrote = self._latest is not None
            if overwrote:
                self._overwritten_count += 1
            self._latest = frame
            self._pushed_count += 1
            self._not_empty.notify_all()
            return overwrote

    def pop_latest(self, timeout: float | None = None) -> ScreenFrame | None:
        """Remove and return the latest frame, waiting up to timeout seconds if empty."""
        with self._not_empty:
            if self._latest is None:
                if timeout is not None and timeout <= 0:
                    return None
                self._not_empty.wait(timeout=timeout)
            frame = self._latest
            if frame is not None:
                self._latest = None
                self._consumed_count += 1
                self._last_read_frame_id = frame.frame_id
            return frame

    def peek(self) -> ScreenFrame | None:
        """Return the newest frame without consuming it."""
        with self._lock:
            return self._latest

    @property
    def size(self) -> int:
        with self._lock:
            return 1 if self._latest is not None else 0

    @property
    def capacity(self) -> int:
        return 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": 1 if self._latest is not None else 0,
                "capacity": 1,
                "pushed": self._pushed_count,
                "overwritten": self._overwritten_count,
                "consumed": self._consumed_count,
            }

    def clear(self) -> None:
        with self._lock:
            self._latest = None


class SnapshotRingBuffer:
    """Bounded ring buffer retaining recent timestamped frames/snapshots for event context."""

    def __init__(self, capacity: int = 8) -> None:
        if capacity <= 0:
            raise ValueError("SnapshotRingBuffer capacity must be > 0")
        self._capacity = capacity
        self._buffer: collections.deque[ScreenFrame] = collections.deque(maxlen=capacity)
        self._lock = threading.Lock()

    def add(self, frame: ScreenFrame) -> None:
        with self._lock:
            self._buffer.append(frame)

    def recent(self, count: int | None = None) -> list[ScreenFrame]:
        with self._lock:
            items = list(self._buffer)
        if count is None:
            return items
        return items[-count:]

    def find_nearest(self, timestamp: float) -> ScreenFrame | None:
        with self._lock:
            if not self._buffer:
                return None
            return min(self._buffer, key=lambda f: abs(f.timestamp - timestamp))

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def capacity(self) -> int:
        return self._capacity


class FIFOFrameBuffer:
    """Unbounded/high-cap FIFO queue kept strictly for Baseline A benchmarking."""

    def __init__(self, max_size: int = 0) -> None:
        self._max_size = max_size  # 0 = unbounded (classic bad FIFO baseline)
        self._queue: collections.deque[ScreenFrame] = collections.deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._pushed_count = 0
        self._dropped_count = 0
        self._consumed_count = 0
        self._peak_size = 0

    def push(self, frame: ScreenFrame) -> bool:
        with self._not_empty:
            dropped = False
            if self._max_size > 0 and len(self._queue) >= self._max_size:
                self._queue.popleft()
                self._dropped_count += 1
                dropped = True
            self._queue.append(frame)
            self._pushed_count += 1
            if len(self._queue) > self._peak_size:
                self._peak_size = len(self._queue)
            self._not_empty.notify()
            return dropped

    def pop(self, timeout: float | None = None) -> ScreenFrame | None:
        with self._not_empty:
            if not self._queue:
                if timeout is not None and timeout <= 0:
                    return None
                self._not_empty.wait(timeout=timeout)
            if not self._queue:
                return None
            frame = self._queue.popleft()
            self._consumed_count += 1
            return frame

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def peak_size(self) -> int:
        with self._lock:
            return self._peak_size

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._queue),
                "peak_size": self._peak_size,
                "pushed": self._pushed_count,
                "dropped": self._dropped_count,
                "consumed": self._consumed_count,
            }
