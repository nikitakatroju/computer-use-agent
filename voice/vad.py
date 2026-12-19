"""Voice Activity Detection (VAD) with WebRTC VAD adapter and stdlib RMS fallback."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from capture.audio import AudioChunk


@dataclass
class VADEvent:
    """Result of evaluating one audio chunk for speech activity."""

    timestamp: float
    is_speech: bool
    energy: float
    state: str  # silence | speech_start | speech_continue | speech_end


class VoiceActivityDetector:
    """Detects speech onset, continuation, and end-of-utterance."""

    def __init__(
        self,
        backend: str = "auto",
        energy_threshold: float = 450.0,
        silence_chunks_to_end: int = 12,
    ) -> None:
        self.energy_threshold = energy_threshold
        self.silence_chunks_to_end = silence_chunks_to_end
        self._in_speech = False
        self._silence_run = 0
        self._webrtc = None
        if backend in {"auto", "webrtc"}:
            try:
                import webrtcvad  # type: ignore[import-not-found]

                self._webrtc = webrtcvad.Vad(2)
            except Exception:
                self._webrtc = None
        self.backend_name = "webrtc" if self._webrtc is not None else "energy"

    @staticmethod
    def _rms_pcm16(samples: bytes) -> float:
        count = len(samples) // 2
        if count == 0:
            return 0.0
        values = struct.unpack(f"<{count}h", samples[: count * 2])
        sq = sum(v * v for v in values) / count
        return math.sqrt(sq)

    def process(self, chunk: AudioChunk) -> VADEvent:
        energy = self._rms_pcm16(chunk.samples)
        if self._webrtc is not None:
            try:
                is_speech = bool(self._webrtc.is_speech(chunk.samples, chunk.sample_rate))
            except Exception:
                is_speech = energy >= self.energy_threshold
        else:
            is_speech = energy >= self.energy_threshold

        if is_speech:
            self._silence_run = 0
            if not self._in_speech:
                self._in_speech = True
                state = "speech_start"
            else:
                state = "speech_continue"
        else:
            if self._in_speech:
                self._silence_run += 1
                if self._silence_run >= self.silence_chunks_to_end:
                    self._in_speech = False
                    self._silence_run = 0
                    state = "speech_end"
                else:
                    state = "speech_continue"
            else:
                state = "silence"

        return VADEvent(
            timestamp=chunk.timestamp,
            is_speech=is_speech,
            energy=round(energy, 2),
            state=state,
        )
