"""Configuration settings loaded from environment variables (and optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv_file(path: str | Path = ".env") -> bool:
    """Load key=value pairs from a .env file into os.environ without overwriting existing vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return False
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # Strip inline comments outside quotes.
        if value and value[0] not in {'"', "'"} and " #" in value:
            value = value.split(" #", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class CaptureSettings:
    target_fps: float = field(default_factory=lambda: _env_float("CAPTURE_TARGET_FPS", 30.0))
    perception_fps: float = field(default_factory=lambda: _env_float("PERCEPTION_TARGET_FPS", 2.0))
    backend: str = field(default_factory=lambda: os.getenv("CAPTURE_BACKEND", "auto"))
    monitor_index: int = field(default_factory=lambda: _env_int("CAPTURE_MONITOR_INDEX", 1))
    max_width: int = field(default_factory=lambda: _env_int("CAPTURE_MAX_WIDTH", 640))
    max_height: int = field(default_factory=lambda: _env_int("CAPTURE_MAX_HEIGHT", 360))
    pixel_diff_threshold: float = field(default_factory=lambda: _env_float("FRAME_DIFF_THRESHOLD", 0.03))
    major_change_threshold: float = field(default_factory=lambda: _env_float("FRAME_MAJOR_THRESHOLD", 0.15))
    periodic_refresh_s: float = field(default_factory=lambda: _env_float("FRAME_PERIODIC_REFRESH_S", 2.0))


@dataclass(frozen=True)
class SchedulerSettings:
    event_queue_capacity: int = field(default_factory=lambda: _env_int("EVENT_QUEUE_CAPACITY", 64))
    snapshot_ring_capacity: int = field(default_factory=lambda: _env_int("SNAPSHOT_RING_CAPACITY", 8))
    default_event_ttl_s: float = field(default_factory=lambda: _env_float("EVENT_DEFAULT_TTL_S", 10.0))
    aging_boost_per_second: float = field(default_factory=lambda: _env_float("EVENT_AGING_FACTOR", 10.0))
    deadline_urgency_window_s: float = field(default_factory=lambda: _env_float("EVENT_DEADLINE_WINDOW_S", 2.0))
    coalesce_window_s: float = field(default_factory=lambda: _env_float("EVENT_COALESCE_WINDOW_S", 0.25))


@dataclass(frozen=True)
class VoiceSettings:
    sample_rate: int = field(default_factory=lambda: _env_int("AUDIO_SAMPLE_RATE", 16000))
    chunk_ms: int = field(default_factory=lambda: _env_int("AUDIO_CHUNK_MS", 30))
    vad_backend: str = field(default_factory=lambda: os.getenv("VAD_BACKEND", "auto"))
    asr_backend: str = field(default_factory=lambda: os.getenv("ASR_BACKEND", "mock"))
    silence_timeout_s: float = field(default_factory=lambda: _env_float("VAD_SILENCE_TIMEOUT_S", 0.8))


@dataclass(frozen=True)
class ReasoningSettings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 15.0))
    min_reuse_confidence: float = field(default_factory=lambda: _env_float("MIN_REUSE_CONFIDENCE", 0.80))
    min_execute_confidence: float = field(default_factory=lambda: _env_float("MIN_EXECUTE_CONFIDENCE", 0.70))
    max_context_age_s: float = field(default_factory=lambda: _env_float("MAX_CONTEXT_AGE_S", 1.5))


@dataclass(frozen=True)
class ExecutionSettings:
    dry_run: bool = field(default_factory=lambda: _env_bool("EXECUTOR_DRY_RUN", True))
    require_confirmation_high_risk: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_CONFIRMATION_HIGH_RISK", True)
    )
    target_revalidate_timeout_s: float = field(
        default_factory=lambda: _env_float("TARGET_REVALIDATE_TIMEOUT_S", 0.5)
    )
    max_safe_retries: int = field(default_factory=lambda: _env_int("MAX_SAFE_RETRIES", 2))
    verification_timeout_s: float = field(default_factory=lambda: _env_float("VERIFICATION_TIMEOUT_S", 2.0))


@dataclass(frozen=True)
class UISettings:
    host: str = field(default_factory=lambda: os.getenv("UI_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("UI_PORT", 8765))


@dataclass(frozen=True)
class Settings:
    env: str = field(default_factory=lambda: os.getenv("AGENT_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("AGENT_LOG_LEVEL", "INFO"))
    log_file: str = field(default_factory=lambda: os.getenv("AGENT_LOG_FILE", ""))
    db_path: str = field(default_factory=lambda: os.getenv("AGENT_DB_PATH", "data/agent_memory.db"))
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    scheduler: SchedulerSettings = field(default_factory=SchedulerSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    reasoning: ReasoningSettings = field(default_factory=ReasoningSettings)
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)
    ui: UISettings = field(default_factory=UISettings)


def load_settings(dotenv_path: str | Path | None = ".env") -> Settings:
    """Create a Settings snapshot from optional .env file and current environment variables."""
    if dotenv_path is not None:
        load_dotenv_file(dotenv_path)
    return Settings()
