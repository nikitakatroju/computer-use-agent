"""Screen and audio capture subsystem."""

from capture.frame_buffer import FIFOFrameBuffer, LatestFrameBuffer, ScreenFrame, SnapshotRingBuffer
from capture.screen import ScreenCapture, SyntheticCaptureBackend, build_capture_backend

__all__ = [
    "FIFOFrameBuffer",
    "LatestFrameBuffer",
    "ScreenCapture",
    "ScreenFrame",
    "SnapshotRingBuffer",
    "SyntheticCaptureBackend",
    "build_capture_backend",
]
