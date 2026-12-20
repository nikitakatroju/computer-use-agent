"""Continuous screen capture with pluggable backends and thumbnail generation.

Backends (selected automatically or explicitly):
1. ``mss``       — fast cross-platform capture when mss is installed.
2. ``win32``     — native Windows GDI BitBlt capture via ctypes (zero pip deps).
3. ``synthetic`` — deterministic frame generator for tests and benchmarks.
"""

from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from capture.frame_buffer import LatestFrameBuffer, ScreenFrame
from monitoring.logger import get_logger

logger = get_logger("capture.screen")

DEFAULT_THUMB_W = 64
DEFAULT_THUMB_H = 36


def get_active_window_title() -> str:
    """Return the active foreground window title on Windows, or empty string."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ""


def make_grayscale_thumbnail_from_rgb(
    rgb_bytes: bytes,
    src_w: int,
    src_h: int,
    dst_w: int = DEFAULT_THUMB_W,
    dst_h: int = DEFAULT_THUMB_H,
) -> bytes:
    """Downsample RGB/BGRX buffer into compact grayscale thumbnail (NumPy fast-path when available)."""
    if not rgb_bytes or src_w <= 0 or src_h <= 0:
        return bytes(dst_w * dst_h)
    bpp = len(rgb_bytes) // (src_w * src_h)
    if bpp < 3:
        return bytes(dst_w * dst_h)

    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.frombuffer(rgb_bytes, dtype=np.uint8, count=src_w * src_h * bpp).reshape(src_h, src_w, bpp)
        ys = np.linspace(0, src_h - 1, dst_h, dtype=np.int32)
        xs = np.linspace(0, src_w - 1, dst_w, dtype=np.int32)
        sub = arr[np.ix_(ys, xs, [0, 1, 2])].astype(np.uint16)
        gray = ((sub[:, :, 0] + (sub[:, :, 1] << 1) + sub[:, :, 2]) >> 2).astype(np.uint8)
        return gray.tobytes()
    except Exception:
        pass

    out = bytearray(dst_w * dst_h)
    x_step = src_w / dst_w
    y_step = src_h / dst_h
    row_stride = src_w * bpp
    for ty in range(dst_h):
        sy = int(ty * y_step)
        row_offset = sy * row_stride
        out_row = ty * dst_w
        for tx in range(dst_w):
            sx = int(tx * x_step)
            idx = row_offset + sx * bpp
            c0 = rgb_bytes[idx]
            c1 = rgb_bytes[idx + 1]
            c2 = rgb_bytes[idx + 2]
            out[out_row + tx] = (c0 + c1 * 2 + c2) >> 2
    return bytes(out)


class ScreenCaptureBackend(ABC):
    """Abstract interface implemented by each screen capture driver."""

    name: str = "base"

    @abstractmethod
    def grab(self) -> tuple[bytes | Any, int, int, str, dict[str, Any]]:
        """Return (image_data, width, height, active_window, metadata)."""

    def close(self) -> None:
        """Release capture resources."""


class MssCaptureBackend(ScreenCaptureBackend):
    """Fast cross-platform capture using the optional ``mss`` package.

    Uses thread-local ``mss.mss()`` instances so Windows GDI device contexts are
    always created and released on the same capture thread.
    """

    name = "mss"

    def __init__(self, monitor_index: int = 1) -> None:
        import mss  # type: ignore[import-not-found]

        self._mss_module = mss
        self._monitor_index = monitor_index
        self._tls = threading.local()
        # Probe once at startup to fail fast if mss cannot query monitors.
        with mss.mss() as probe:
            _ = probe.monitors

    def _get_sct(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            sct = self._mss_module.mss()
            monitors = sct.monitors
            self._tls.sct = sct
            self._tls.monitor = monitors[min(self._monitor_index, len(monitors) - 1)]
        return sct, self._tls.monitor

    def grab(self) -> tuple[bytearray | bytes, int, int, str, dict[str, Any]]:
        try:
            sct, monitor = self._get_sct()
            shot = sct.grab(monitor)
        except Exception:
            # Reset thread-local GDI handle on transient Windows BitBlt error.
            self.close()
            sct, monitor = self._get_sct()
            shot = sct.grab(monitor)
        return shot.raw, shot.width, shot.height, get_active_window_title(), {"format": "BGRA"}

    def close(self) -> None:
        sct = getattr(self._tls, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._tls.sct = None
            self._tls.monitor = None


class Win32CaptureBackend(ScreenCaptureBackend):
    """Native Windows GDI screen capture using stdlib ctypes (zero external deps)."""

    name = "win32"

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32CaptureBackend requires Windows")
        self._user32 = ctypes.windll.user32
        self._gdi32 = ctypes.windll.gdi32
        self._width = self._user32.GetSystemMetrics(0)
        self._height = self._user32.GetSystemMetrics(1)
        if self._width <= 0 or self._height <= 0:
            raise RuntimeError("Invalid Windows screen dimensions")

    def grab(self) -> tuple[bytes, int, int, str, dict[str, Any]]:
        from ctypes import wintypes

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        w, h = self._width, self._height
        hwnd = self._user32.GetDesktopWindow()
        src_dc = self._user32.GetWindowDC(hwnd)
        if not src_dc:
            raise RuntimeError("GetWindowDC failed")
        mem_dc = None
        bmp = None
        old_bmp = None
        try:
            mem_dc = self._gdi32.CreateCompatibleDC(src_dc)
            bmp = self._gdi32.CreateCompatibleBitmap(src_dc, w, h)
            old_bmp = self._gdi32.SelectObject(mem_dc, bmp)
            # SRCCOPY = 0x00CC0020
            if not self._gdi32.BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, 0x00CC0020):
                raise RuntimeError("BitBlt failed")

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf_size = w * h * 4
            buf = ctypes.create_string_buffer(buf_size)
            lines = self._gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
            if lines != h:
                raise RuntimeError(f"GetDIBits returned {lines} lines (expected {h})")

            return buf.raw, w, h, get_active_window_title(), {"format": "BGRA"}
        finally:
            if old_bmp and mem_dc:
                self._gdi32.SelectObject(mem_dc, old_bmp)
            if bmp:
                self._gdi32.DeleteObject(bmp)
            if mem_dc:
                self._gdi32.DeleteDC(mem_dc)
            self._user32.ReleaseDC(hwnd, src_dc)


class SyntheticCaptureBackend(ScreenCaptureBackend):
    """Deterministic frame generator for unit tests, CI, and benchmarks."""

    name = "synthetic"

    def __init__(
        self,
        width: int = DEFAULT_THUMB_W,
        height: int = DEFAULT_THUMB_H,
        frame_fn: Callable[[int], tuple[bytes, str, dict[str, Any]]] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self._frame_fn = frame_fn
        self._counter = 0
        self._fail_remaining = 0

    def inject_failures(self, count: int) -> None:
        self._fail_remaining = count

    def grab(self) -> tuple[bytes, int, int, str, dict[str, Any]]:
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise RuntimeError("Injected synthetic capture failure")
        idx = self._counter
        self._counter += 1
        if self._frame_fn is not None:
            data, window, meta = self._frame_fn(idx)
            return data, self.width, self.height, window, meta
        # Default: gently static gray frame with tiny corner clock pixel.
        base = bytearray([120] * (self.width * self.height * 3))
        base[0] = (idx * 7) % 256
        return bytes(base), self.width, self.height, "Desktop", {"synthetic_index": idx}


def build_capture_backend(backend: str = "auto", monitor_index: int = 1) -> ScreenCaptureBackend:
    """Instantiate the requested screen capture backend with clean fallback."""
    choice = backend.lower()
    if choice == "synthetic":
        return SyntheticCaptureBackend()
    if choice == "mss":
        return MssCaptureBackend(monitor_index=monitor_index)
    if choice == "win32":
        return Win32CaptureBackend()

    # auto: mss -> win32 -> synthetic
    try:
        return MssCaptureBackend(monitor_index=monitor_index)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            return Win32CaptureBackend()
        except Exception as exc:
            logger.warning("Win32 capture unavailable (%s); falling back to synthetic backend", exc)
    return SyntheticCaptureBackend()


class ScreenCapture:
    """Continuously captures timestamped frames into a callback or LatestFrameBuffer."""

    def __init__(
        self,
        target_fps: float = 30.0,
        backend: ScreenCaptureBackend | str = "auto",
        monitor_index: int = 1,
        thumb_width: int = DEFAULT_THUMB_W,
        thumb_height: int = DEFAULT_THUMB_H,
        max_consecutive_failures: int = 10,
    ) -> None:
        self.target_fps = max(1.0, float(target_fps))
        self.frame_interval = 1.0 / self.target_fps
        self.backend = (
            build_capture_backend(backend, monitor_index=monitor_index)
            if isinstance(backend, str)
            else backend
        )
        self.thumb_width = thumb_width
        self.thumb_height = thumb_height
        self.max_consecutive_failures = max_consecutive_failures

        self._frame_id = 0
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._consecutive_failures = 0
        self.total_captured = 0
        self.total_failures = 0
        self._started_at: float | None = None

    def capture_once(self) -> ScreenFrame:
        """Capture a single frame synchronously with timestamp and thumbnail."""
        try:
            image, width, height, window, meta = self.backend.grab()
            with self._lock:
                self._consecutive_failures = 0
        except Exception:
            with self._lock:
                self._consecutive_failures += 1
                self.total_failures += 1
            raise

        now = time.perf_counter()
        wall = time.time()
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self.total_captured += 1

        thumb: bytes | None = None
        if isinstance(image, (bytes, bytearray, memoryview)):
            thumb = make_grayscale_thumbnail_from_rgb(
                image,  # type: ignore[arg-type]
                width,
                height,
                self.thumb_width,
                self.thumb_height,
            )

        return ScreenFrame(
            frame_id=fid,
            timestamp=now,
            wall_time=wall,
            width=width,
            height=height,
            image=image,
            active_window=window,
            backend=self.backend.name,
            thumbnail=thumb,
            thumb_width=self.thumb_width,
            thumb_height=self.thumb_height,
            metadata=meta,
        )

    def start_background(
        self,
        buffer: LatestFrameBuffer | None = None,
        on_frame: Callable[[ScreenFrame], None] | None = None,
    ) -> None:
        """Start continuous capture on a dedicated worker thread."""
        if self._running:
            return
        self._running = True
        self._started_at = time.perf_counter()

        def _loop() -> None:
            next_deadline = time.perf_counter()
            try:
                while self._running:
                    try:
                        frame = self.capture_once()
                        if buffer is not None:
                            buffer.push(frame)
                        if on_frame is not None:
                            on_frame(frame)
                    except Exception as exc:
                        logger.warning(
                            "Capture failure #%d (%s)", self._consecutive_failures, exc
                        )
                        if self._consecutive_failures >= self.max_consecutive_failures:
                            logger.error("Max consecutive capture failures reached; stopping loop")
                            self._running = False
                            break
                        time.sleep(min(0.25, self.frame_interval * 2))

                    next_deadline += self.frame_interval
                    sleep_for = next_deadline - time.perf_counter()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    else:
                        # Catch up without burst-sleeping.
                        next_deadline = time.perf_counter()
            finally:
                # Release thread-local GDI handles on the capture thread itself.
                self.backend.close()

        self._thread = threading.Thread(target=_loop, name="screen-capture", daemon=True)
        self._thread.start()
        logger.info(
            "Screen capture started (backend=%s, target_fps=%.1f)",
            self.backend.name,
            self.target_fps,
        )

    async def run_async(
        self,
        duration_s: float,
        on_frame: Callable[[ScreenFrame], None],
    ) -> None:
        """Run capture loop inside asyncio using thread offloading for grab calls."""
        self._running = True
        self._started_at = time.perf_counter()
        end_at = self._started_at + duration_s
        next_deadline = self._started_at
        try:
            while self._running and time.perf_counter() < end_at:
                try:
                    frame = await asyncio.to_thread(self.capture_once)
                    on_frame(frame)
                except Exception as exc:
                    logger.warning("Async capture error: %s", exc)
                next_deadline += self.frame_interval
                sleep_for = next_deadline - time.perf_counter()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                else:
                    next_deadline = time.perf_counter()
        finally:
            self._running = False

    def stop(self) -> None:
        """Stop background capture and release backend resources."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.backend.close()
        logger.info(
            "Screen capture stopped (captured=%d, failures=%d)",
            self.total_captured,
            self.total_failures,
        )

    @property
    def measured_fps(self) -> float:
        if self._started_at is None or self.total_captured == 0:
            return 0.0
        elapsed = time.perf_counter() - self._started_at
        return self.total_captured / elapsed if elapsed > 0 else 0.0
