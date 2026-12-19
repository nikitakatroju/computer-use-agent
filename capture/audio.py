"""Audio capture adapter supporting sounddevice with safe mock/synthetic fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class AudioChunk:
    """Short PCM microphone audio chunk with timestamp."""

    chunk_id: int
    timestamp: float
    sample_rate: int
    samples: bytes  # 16-bit signed mono PCM


class AudioCapture:
    """Microphone capture wrapper; requires ``sounddevice`` for live recording."""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 30) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.blocksize = int(sample_rate * chunk_ms / 1000)
        self._chunk_id = 0
        self._stream = None
        self._available = False
        try:
            import sounddevice  # type: ignore[import-not-found]  # noqa: F401

            self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def start(self, on_chunk: Callable[[AudioChunk], None]) -> bool:
        """Start live microphone stream. Returns False if sounddevice is unavailable."""
        if not self._available:
            return False
        import sounddevice as sd  # type: ignore[import-not-found]

        def _callback(indata, frames, time_info, status) -> None:  # noqa: ARG001
            self._chunk_id += 1
            on_chunk(
                AudioChunk(
                    chunk_id=self._chunk_id,
                    timestamp=time.perf_counter(),
                    sample_rate=self.sample_rate,
                    samples=indata.tobytes(),
                )
            )

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.blocksize,
            callback=_callback,
        )
        self._stream.start()
        return True

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
