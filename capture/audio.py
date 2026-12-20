"""Microphone audio capture with live sounddevice driver and synthetic PCM test source."""

from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class AudioChunk:
    """Short PCM microphone audio chunk with monotonic timestamp."""

    chunk_id: int
    timestamp: float
    sample_rate: int
    samples: bytes  # 16-bit signed mono PCM


class SyntheticAudioSource:
    """Generates deterministic 16-bit PCM silence and speech-like tone chunks for tests."""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 30) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.samples_per_chunk = int(sample_rate * chunk_ms / 1000)
        self._chunk_id = 0

    def make_silence(self, timestamp: float | None = None) -> AudioChunk:
        self._chunk_id += 1
        return AudioChunk(
            chunk_id=self._chunk_id,
            timestamp=time.perf_counter() if timestamp is None else timestamp,
            sample_rate=self.sample_rate,
            samples=bytes(self.samples_per_chunk * 2),
        )

    def make_speech_tone(
        self,
        amplitude: int = 5000,
        freq_hz: float = 440.0,
        timestamp: float | None = None,
    ) -> AudioChunk:
        self._chunk_id += 1
        pcm = bytearray()
        for i in range(self.samples_per_chunk):
            val = int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / self.sample_rate))
            pcm.extend(struct.pack("<h", max(-32768, min(32767, val))))
        return AudioChunk(
            chunk_id=self._chunk_id,
            timestamp=time.perf_counter() if timestamp is None else timestamp,
            sample_rate=self.sample_rate,
            samples=bytes(pcm),
        )


class AudioCapture:
    """Microphone capture wrapper with enable/disable gating and clean unavailable state."""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 30) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.blocksize = int(sample_rate * chunk_ms / 1000)
        self._chunk_id = 0
        self._stream = None
        self._lock = threading.Lock()
        self._enabled = False
        self.last_error: str = ""
        self._available = False
        try:
            import sounddevice  # type: ignore[import-not-found]  # noqa: F401

            self._available = True
        except Exception:
            self._available = False
            self.last_error = "sounddevice not installed"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled

    def start(self, on_chunk: Callable[[AudioChunk], None]) -> bool:
        """Start live microphone stream. Returns False if unavailable or hardware missing."""
        if not self._available:
            self.last_error = "sounddevice library not installed"
            return False
        import sounddevice as sd  # type: ignore[import-not-found]

        def _callback(indata, frames, time_info, status) -> None:  # noqa: ARG001
            if not self.enabled:
                return
            self._chunk_id += 1
            on_chunk(
                AudioChunk(
                    chunk_id=self._chunk_id,
                    timestamp=time.perf_counter(),
                    sample_rate=self.sample_rate,
                    samples=indata.tobytes(),
                )
            )

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.blocksize,
                callback=_callback,
            )
            self._stream.start()
            self.set_enabled(True)
            self.last_error = ""
            return True
        except Exception as exc:
            self.last_error = f"microphone unavailable: {exc}"
            self._stream = None
            return False

    def stop(self) -> None:
        self.set_enabled(False)
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
