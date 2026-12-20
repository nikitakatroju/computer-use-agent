"""Streaming speech recognition provider abstraction + live HTTP adapters + offline mock."""

from __future__ import annotations

import collections
import io
import itertools
import json
import os
import time
import urllib.error
import urllib.request
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass

from capture.audio import AudioChunk
from voice.vad import VADEvent

_CORRECTION_CUES = (
    "actually",
    "instead",
    "never mind",
    "nevermind",
    "cancel",
    "stop",
    "don't do that",
    "dont do that",
    "no,",
)


@dataclass
class TranscriptSegment:
    """Incremental speech-to-text output chunk."""

    instruction_id: str
    text: str
    is_final: bool
    timestamp: float
    confidence: float = 0.95
    is_correction: bool = False
    speech_start_ts: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "instruction_id": self.instruction_id,
            "text": self.text,
            "is_final": self.is_final,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "is_correction": self.is_correction,
            "speech_start_ts": self.speech_start_ts,
        }


def _pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class StreamingASRProvider(ABC):
    """Pluggable interface for streaming speech-to-text providers."""

    name: str = "base"

    @property
    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    @abstractmethod
    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
        confidence: float = 0.95,
        speech_start_ts: float | None = None,
    ) -> TranscriptSegment:
        """Normalize and emit a transcript segment."""

    def feed_audio(self, chunk: AudioChunk, vad_event: VADEvent) -> list[TranscriptSegment]:
        """Consume an audio chunk + VAD state and return any emitted partial/final segments."""
        return []


class MockStreamingASR(StreamingASRProvider):
    """Deterministic streaming ASR for offline mode, UI simulation, and automated tests."""

    name = "mock"

    def __init__(self) -> None:
        self._seq = itertools.count(1)
        self._active_id: str | None = None
        self._scripted_utterances: collections.deque[str] = collections.deque()
        self._speech_chunk_count = 0
        self._current_speech_start: float | None = None

    def queue_utterance(self, text: str) -> None:
        """Queue text to be incrementally emitted when synthetic/live speech audio arrives."""
        self._scripted_utterances.append(text.strip())

    def next_instruction_id(self) -> str:
        self._active_id = f"inst_{next(self._seq):03d}"
        return self._active_id

    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
        confidence: float = 0.95,
        speech_start_ts: float | None = None,
    ) -> TranscriptSegment:
        iid = instruction_id or self._active_id or self.next_instruction_id()
        lower = text.lower().strip()
        is_correction = any(cue in lower for cue in _CORRECTION_CUES)
        ts = time.perf_counter() if timestamp is None else timestamp
        segment = TranscriptSegment(
            instruction_id=iid,
            text=text.strip(),
            is_final=is_final,
            timestamp=ts,
            confidence=confidence,
            is_correction=is_correction,
            speech_start_ts=speech_start_ts if speech_start_ts is not None else ts,
        )
        if is_final:
            self._active_id = None
        return segment

    def feed_audio(self, chunk: AudioChunk, vad_event: VADEvent) -> list[TranscriptSegment]:
        if vad_event.state == "speech_start":
            self._speech_chunk_count = 1
            self._current_speech_start = chunk.timestamp
            self.next_instruction_id()
            if self._scripted_utterances:
                words = self._scripted_utterances[0].split()
                partial = " ".join(words[: max(1, len(words) // 2)])
                return [
                    self.emit_transcript(
                        partial,
                        is_final=False,
                        timestamp=chunk.timestamp,
                        speech_start_ts=self._current_speech_start,
                    )
                ]
            return []

        if vad_event.state == "speech_continue":
            self._speech_chunk_count += 1
            return []

        if vad_event.state == "speech_end":
            self._speech_chunk_count = 0
            if self._scripted_utterances:
                full = self._scripted_utterances.popleft()
                return [
                    self.emit_transcript(
                        full,
                        is_final=True,
                        timestamp=chunk.timestamp,
                        speech_start_ts=self._current_speech_start,
                    )
                ]
        return []


class DeepgramStreamingASR(StreamingASRProvider):
    """Deepgram VAD-segmented HTTPS utterance ASR adapter (activates when DEEPGRAM_API_KEY is set).

    Note: buffers PCM chunks during speech (capped at 30s) and submits WAV on speech_end
    over HTTPS to ``/v1/listen``. True bidirectional WebSocket streaming is not yet used.
    """

    name = "deepgram"
    streaming_mode = "vad_segmented_http"
    max_buffer_seconds = 30

    def __init__(self, api_key: str | None = None, model: str = "nova-2", timeout_s: float = 10.0) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("DEEPGRAM_API_KEY", "")).strip()
        self.model = model
        self.timeout_s = timeout_s
        self._seq = itertools.count(1)
        self._pcm_buffer = bytearray()
        self._sample_rate = 16000
        self._speech_start_ts: float | None = None
        self.last_error: str = ""

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else "DEEPGRAM_API_KEY is not configured"

    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
        confidence: float = 0.95,
        speech_start_ts: float | None = None,
    ) -> TranscriptSegment:
        iid = instruction_id or f"dg_{next(self._seq):04d}"
        lower = text.lower().strip()
        ts = time.perf_counter() if timestamp is None else timestamp
        return TranscriptSegment(
            instruction_id=iid,
            text=text.strip(),
            is_final=is_final,
            timestamp=ts,
            confidence=confidence,
            is_correction=any(cue in lower for cue in _CORRECTION_CUES),
            speech_start_ts=speech_start_ts,
        )

    def feed_audio(self, chunk: AudioChunk, vad_event: VADEvent) -> list[TranscriptSegment]:
        if not self.available:
            return []
        self._sample_rate = chunk.sample_rate
        if vad_event.state == "speech_start":
            self._pcm_buffer.clear()
            self._speech_start_ts = chunk.timestamp
            self._pcm_buffer.extend(chunk.samples)
            return []
        if vad_event.state == "speech_continue":
            max_bytes = self._sample_rate * 2 * self.max_buffer_seconds
            if len(self._pcm_buffer) < max_bytes:
                self._pcm_buffer.extend(chunk.samples[: max_bytes - len(self._pcm_buffer)])
            return []
        if vad_event.state == "speech_end" and self._pcm_buffer:
            wav_bytes = _pcm16_to_wav_bytes(bytes(self._pcm_buffer), self._sample_rate)
            self._pcm_buffer.clear()
            text, conf = self._transcribe_wav(wav_bytes)
            if text:
                return [
                    self.emit_transcript(
                        text,
                        is_final=True,
                        confidence=conf,
                        speech_start_ts=self._speech_start_ts,
                    )
                ]
        return []

    def _transcribe_wav(self, wav_bytes: bytes) -> tuple[str, float]:
        url = f"https://api.deepgram.com/v1/listen?model={self.model}&smart_format=true"
        req = urllib.request.Request(
            url,
            data=wav_bytes,
            headers={
                "Authorization": f"Token {self._api_key}",
                "Content-Type": "audio/wav",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.last_error = ""
            alt = data["results"]["channels"][0]["alternatives"][0]
            return str(alt.get("transcript", "")).strip(), float(alt.get("confidence", 0.9))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return "", 0.0


class OpenAIWhisperASR(StreamingASRProvider):
    """OpenAI VAD-segmented HTTPS audio transcription adapter (activates when OPENAI_API_KEY is set)."""

    name = "whisper"
    streaming_mode = "vad_segmented_http"
    max_buffer_seconds = 30

    def __init__(self, api_key: str | None = None, model: str = "whisper-1", timeout_s: float = 15.0) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        self.model = model
        self.timeout_s = timeout_s
        self._seq = itertools.count(1)
        self._pcm_buffer = bytearray()
        self._sample_rate = 16000
        self._speech_start_ts: float | None = None
        self.last_error: str = ""

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else "OPENAI_API_KEY is not configured"

    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
        confidence: float = 0.93,
        speech_start_ts: float | None = None,
    ) -> TranscriptSegment:
        iid = instruction_id or f"wh_{next(self._seq):04d}"
        lower = text.lower().strip()
        ts = time.perf_counter() if timestamp is None else timestamp
        return TranscriptSegment(
            instruction_id=iid,
            text=text.strip(),
            is_final=is_final,
            timestamp=ts,
            confidence=confidence,
            is_correction=any(cue in lower for cue in _CORRECTION_CUES),
            speech_start_ts=speech_start_ts,
        )

    def feed_audio(self, chunk: AudioChunk, vad_event: VADEvent) -> list[TranscriptSegment]:
        if not self.available:
            return []
        self._sample_rate = chunk.sample_rate
        if vad_event.state == "speech_start":
            self._pcm_buffer.clear()
            self._speech_start_ts = chunk.timestamp
            self._pcm_buffer.extend(chunk.samples)
            return []
        if vad_event.state == "speech_continue":
            max_bytes = self._sample_rate * 2 * self.max_buffer_seconds
            if len(self._pcm_buffer) < max_bytes:
                self._pcm_buffer.extend(chunk.samples[: max_bytes - len(self._pcm_buffer)])
            return []
        if vad_event.state == "speech_end" and self._pcm_buffer:
            wav_bytes = _pcm16_to_wav_bytes(bytes(self._pcm_buffer), self._sample_rate)
            self._pcm_buffer.clear()
            text = self._transcribe_wav(wav_bytes)
            if text:
                return [
                    self.emit_transcript(
                        text,
                        is_final=True,
                        speech_start_ts=self._speech_start_ts,
                    )
                ]
        return []

    def _transcribe_wav(self, wav_bytes: bytes) -> str:
        boundary = "----ComputerUseAgentBoundary7MA4YWxkTrZu0gW"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n{self.model}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="utterance.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            "https://api.openai.com/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.last_error = ""
            return str(data.get("text", "")).strip()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return ""


def build_asr_provider(backend: str = "mock") -> StreamingASRProvider:
    """Instantiate the configured ASR provider (honestly reporting unavailable state if unconfigured)."""
    choice = backend.strip().lower()
    if choice == "deepgram":
        return DeepgramStreamingASR()
    if choice in {"whisper", "openai"}:
        return OpenAIWhisperASR()
    return MockStreamingASR()
