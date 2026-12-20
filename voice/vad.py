"""Voice Activity Detection (VAD) supporting WebRTC, Silero (optional), and RMS energy."""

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
    """Detects speech onset, continuation, and end-of-utterance with timing telemetry."""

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
        self.last_speech_start_ts: float | None = None
        self.last_speech_end_ts: float | None = None
        self._webrtc = None
        self._silero_model = None

        if backend in {"auto", "webrtc"}:
            try:
                import webrtcvad  # type: ignore[import-not-found]

                self._webrtc = webrtcvad.Vad(2)
            except Exception:
                self._webrtc = None

        if self._webrtc is None and backend == "silero":
            try:
                import torch  # type: ignore[import-not-found]

                model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
                self._silero_model = model
            except Exception:
                self._silero_model = None

        if self._webrtc is not None:
            self.backend_name = "webrtc"
        elif self._silero_model is not None:
            self.backend_name = "silero"
        else:
            self.backend_name = "energy"

    @staticmethod
    def _rms_pcm16(samples: bytes) -> float:
        count = len(samples) // 2
        if count == 0:
            return 0.0
        values = struct.unpack(f"<{count}h", samples[: count * 2])
        sq = sum(v * v for v in values) / count
        return math.sqrt(sq)

    def reset(self) -> None:
        self._in_speech = False
        self._silence_run = 0

    def process(self, chunk: AudioChunk) -> VADEvent:
        energy = self._rms_pcm16(chunk.samples)
        if self._webrtc is not None:
            try:
                is_speech = bool(self._webrtc.is_speech(chunk.samples, chunk.sample_rate))
            except Exception:
                is_speech = energy >= self.energy_threshold
        elif self._silero_model is not None:
            try:
                import torch  # type: ignore[import-not-found]

                count = len(chunk.samples) // 2
                pcm = struct.unpack(f"<{count}h", chunk.samples[: count * 2])
                tensor = torch.tensor(pcm, dtype=torch.float32) / 32768.0
                prob = float(self._silero_model(tensor, chunk.sample_rate).item())
                is_speech = prob >= 0.5
            except Exception:
                is_speech = energy >= self.energy_threshold
        else:
            is_speech = energy >= self.energy_threshold

        if is_speech:
            self._silence_run = 0
            if not self._in_speech:
                self._in_speech = True
                self.last_speech_start_ts = chunk.timestamp
                state = "speech_start"
            else:
                state = "speech_continue"
        else:
            if self._in_speech:
                self._silence_run += 1
                if self._silence_run >= self.silence_chunks_to_end:
                    self._in_speech = False
                    self._silence_run = 0
                    self.last_speech_end_ts = chunk.timestamp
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
