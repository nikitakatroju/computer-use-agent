# computer-use-agent

A real-time, voice-driven computer-use AI agent with adaptive screen perception, context-aware reasoning, strict structured command validation, safety gating, single-executor coordination, and closed-loop verification.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system design and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for actual measured performance results.

---

## Architecture (13 Logical Subsystems + Orchestrator & UI)

1. **Multimodal Input** (`capture/screen.py`, `capture/audio.py`, `voice/vad.py`, `voice/speech_recognition.py`)
2. **Real-Time Perception** (`capture/frame_buffer.py`, `perception/frame_selector.py`, `perception/accessibility.py`, `perception/browser_dom.py`, `perception/ocr.py`, `perception/ui_detector.py`)
3. **Adaptive Event Scheduler** (`perception/event_detector.py`, `scheduler/event_policy.py`, `scheduler/event_queue.py`, `scheduler/event_scheduler.py`)
4. **Semantic Environment Memory** (`intelligence/environment.py`, `intelligence/semantic_memory.py`, `storage/database.py`, `storage/memory_repository.py`)
5. **Context Consistency Manager** (`intelligence/context_manager.py`)
6. **Intent & Predictive Intelligence** (`intelligence/intent.py`, `intelligence/instruction_manager.py`, `intelligence/predictor.py`, `voice/interruption.py`)
7. **Confidence & Uncertainty Manager** (`intelligence/confidence.py`)
8. **Hybrid Reasoning Engine** (`reasoning/fast_path.py`, `reasoning/cache.py`, `reasoning/model.py`, `reasoning/planner.py`, `reasoning/prompts.py`)
9. **Structured Command Parser** (`execution/command_schema.py`, `execution/command_parser.py`)
10. **Action Safety & Transaction Manager** (`execution/validator.py`, `execution/safety_manager.py`)
11. **Single Action Executor** (`execution/controller.py`)
12. **Closed-Loop Feedback & Recovery** (`execution/recovery.py`)
13. **Monitoring & Benchmarking** (`monitoring/logger.py`, `monitoring/metrics.py`, `monitoring/benchmark.py`)
- **Orchestrator & UX:** `agent/orchestrator.py`, `ui/web_console.py`, `main.py`

---

## Installation & Setup

### 1. Create a virtual environment and install core dependencies

Recommended Python: **3.11 or 3.12** (also tested and verified on **Python 3.14.7** for core dependencies).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Core dependencies installed from [requirements.txt](requirements.txt):
- `pydantic` — strict command schema validation (`extra="forbid"`, strict int checks, forbidden shell-key filtering)
- `numpy` — vectorized grayscale thumbnailing and frame diff / MSE / SSIM computation
- `mss` — fast cross-platform screen capture (with automatic native Win32 GDI `BitBlt` and `synthetic` fallbacks)
- `psutil` — live process CPU and RSS memory telemetry
- `pytest` — automated unit, integration, reliability, safety, and benchmark test suites

Optional phase-specific libraries (`pywinauto`, `playwright`, `paddleocr`, `sounddevice`, `webrtcvad`, `pyautogui`) are commented in [requirements.txt](requirements.txt) so you install only what you enable. Check Python wheel compatibility before installing heavy native packages (notably `paddleocr` and `webrtcvad` on Python 3.14).

### 2. Configure environment variables

Copy [.env.example](.env.example) to `.env` (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

### 3. Provider configuration guide (ASR & Multimodal LLM)

Both speech recognition and reasoning run behind clean provider interfaces so you can run **offline/demo mode** with zero API keys or connect live cloud providers via `.env`:

| Component | Env Variable | Options | Transport / Auth | Required Key |
| --- | --- | --- | --- | --- |
| Reasoning LLM | `LLM_PROVIDER` | `mock` (default), `gemini` (`gemini-2.5-flash`), `openai` (`gpt-4o-mini`) | Direct HTTPS REST (`x-goog-api-key` header for Gemini; `Authorization: Bearer` for OpenAI); supports optional base64 screenshot attachments | `GEMINI_API_KEY` or `OPENAI_API_KEY` |
| Speech Recognition | `ASR_BACKEND` | `mock` (default), `deepgram`, `whisper` | VAD-segmented HTTPS WAV upload (30s PCM cap; not yet bidirectional WebSocket streaming) | `DEEPGRAM_API_KEY` or `OPENAI_API_KEY` |
| Screen Capture | `CAPTURE_BACKEND` | `auto` (default), `mss`, `win32`, `synthetic` | Thread-local `mss` GDI → native Win32 GDI → synthetic | None |
| Safe Mode | `EXECUTOR_DRY_RUN` | `true` (default) / `false` | Live mode supports DOM/UIA hooks + PyAutoGUI pointer/key/tab shortcuts; unimplemented live OS actions fail explicitly rather than faking success | None |

If a cloud provider is selected without its API key, the provider explicitly reports `available=False` and explains the missing environment variable instead of crashing or pretending to succeed.

### Security Model (Web Console & Execution)

- **Web Console (`ui/web_console.py`):** Binds strictly to loopback (`127.0.0.1`, `localhost`, `::1`) unless `--allow-remote` is explicitly passed; enforces a per-session random `X-Agent-Token` header on all `/api/*` HTTP requests, blocks cross-origin `Origin` headers (`403 Forbidden`), caps POST body size at 64 KB (`413`), sets `X-Frame-Options: DENY` / `X-Content-Type-Options: nosniff`, and renders confirmation controls via DOM APIs without inline `onclick` interpolation.
- **Policy Risk Floor (`execution/safety_manager.py`):** Effective risk is `max(model_risk, DEFAULT_ACTION_RISK[action])`, so an untrusted model cannot downgrade `move_file` or `delete_file` to `low` to skip user confirmation.
- **Strict Pydantic v2 Schema (`execution/command_schema.py`):** Rejects extra fields, `bool`-as-`int`, unsafe `command_id` characters, recursive nested shell/eval keys, non-`http(s)` URL schemes, `..` path traversal, and `wait > 30s`.

---

## Usage & End-to-End Demonstration

### Launch the Web Control Console (Recommended UI)

```powershell
python main.py ui --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in your browser to:
- Start / stop real-time capture and adaptive perception
- Enable / disable microphone input
- Submit partial or final transcripts and view live transcription
- Inspect current interpreted instruction, version, intent, and planned JSON actions
- Interrupt active tasks immediately
- **Approve or reject** high-risk operations (e.g., `delete_file`, `send_email`)
- Inspect execution history, errors, provider readiness, and live FPS / frame-age / memory metrics

### Interactive Terminal CLI

```powershell
python main.py interactive --backend auto
```

Supports `start`, `stop`, `mic on|off`, `partial <text>`, `say <text>`, `interrupt`, `approve <id>`, `reject <id>`, `status`, and `quit`.

### Offline End-to-End 13-Subsystem Demo

```powershell
python main.py demo
```

Demonstrates partial speech predictive preparation (non-executing), mid-sentence interruption superseding v1, ordinal resolution (`"open the second result"`), deterministic fast-path execution, high-risk confirmation gating (`delete_file`), interactive rejection, and metrics output.

### Phase 1 Live Screen Capture Test

```powershell
python main.py capture --duration 5 --backend auto --target-fps 30 --perception-fps 2
```

### Run Reproducible Benchmarks

```powershell
python main.py benchmark --frames 180 --capture-fps 30 --perception-fps 2
```

---

## Testing Guide

Run the full automated suite (unit, integration, reliability, safety, and benchmark invariants — zero real destructive actions):

```powershell
pytest -v
```

Test layout (41 automated tests):
- `tests/unit/` — capture, capacity-1 buffer, smart frame selector, event queue aging/coalescing/deadlines, semantic memory relationships/invalidation, audio/VAD/ASR, intent/interruption, Pydantic strict schema, streaming JSON parser, hybrid reasoning, single-executor mutex serialization, side-effect recovery guard.
- `tests/integration/` — full `ComputerUseAgent` pipeline and `AgentWebConsole` route & confirmation flows.
- `tests/reliability/` — slow AI consumer vs. 30 FPS producer, transient 1-frame popups, model timeouts, network errors, malformed JSON, disallowed shell actions, stale targets/expired coordinates, superseded instructions, duplicate-execution prevention.
- `tests/security/` — web console token/CSRF/loopback/XSS checks, policy risk-floor enforcement, nested shell-key / URL-scheme / path-traversal validation, Gemini header-only API key check, bounded ASR buffers, live executor honesty, event deduplication, parser recovery, and non-zero benchmark frame-age validation.
- `tests/benchmark/` — quantitative verification of FIFO vs. Latest Frame vs. Hybrid Scheduler invariants.

---

## Implementation Status Matrix

| Component | Status | Notes |
| --- | --- | --- |
| Screen Capture (`mss`, Win32 GDI, Synthetic) | **Implemented & tested** | Thread-local `mss` GDI capture verified live on Windows (0 failures, ~16.5 FPS on host display) |
| Latest Frame Buffer + Smart Selector + Adaptive Event Scheduler | **Implemented & tested** | Capacity-1 overwrite, aging, coalescing, deadline urgency, 0% transient event miss rate in benchmark |
| Semantic Memory + SQLite Persistence | **Implemented & tested** | Parent-child hierarchy, ordinals, state versioning, TTL & non-destructive coordinate invalidation |
| Audio Capture + VAD + Streaming ASR Interface | **Implemented (live mic/cloud requires optional deps/keys)** | `SyntheticAudioSource`, energy VAD, and `MockStreamingASR` fully tested; `sounddevice`, `webrtcvad`, `DeepgramStreamingASR`, `OpenAIWhisperASR` ready when configured |
| Accessibility (UIA), Browser DOM (Playwright), OCR (PaddleOCR) | **Implemented adapters (optional deps)** | Clean adapters with graceful unavailable states; install optional libraries when enabling live extraction |
| Context Consistency, Confidence, Intent, Prediction, Interruption | **Implemented & tested** | Ordinal/deictic resolution, clarification prompts, `PREDICTED -> PREPARED -> AUTHORIZED -> EXECUTABLE`, irreversible in-flight guard |
| Hybrid Reasoning Engine (Fast Path, Cache, Mock, Gemini, OpenAI) | **Implemented & tested (cloud LLMs require API keys)** | Deterministic fast path + versioned cache + offline mock tested; Gemini/OpenAI REST adapters ready with env keys |
| Pydantic v2 Command Schema, Streaming Parser, Validator, Safety, Single Executor, Closed-Loop Recovery | **Implemented & tested** | Strict Pydantic v2 active, interactive confirmation queue, mutex executor, no blind side-effect retries |
| Web Control Console & Interactive CLI | **Implemented & tested** | All 10 UX capabilities wired directly to live `ComputerUseAgent` state |

---

## Known Limitations & Future Improvements

- **Live capture FPS on Windows GDI:** Full-screen GDI `BitBlt` via `mss` measured ~16.5 FPS on a high-DPI Windows display; integrating DXGI Desktop Duplication (`dxcam`) can achieve sustained 30–60 FPS with lower CPU usage.
- **Optional native libraries on Python 3.14:** Packages like `paddleocr` and `webrtcvad` target Python 3.11/3.12 wheels; use Python 3.11/3.12 if enabling those optional adapters.
- **True bidirectional WebSocket ASR:** Current `DeepgramStreamingASR` and `OpenAIWhisperASR` adapters batch VAD-segmented utterances over HTTPS using stdlib `urllib` (zero extra dependencies); adding persistent WebSocket streaming would further cut partial-transcript latency.
- **Live OS action coverage:** In live mode (`--live-exec`), DOM and UIA handlers can be expanded with rich Playwright/pywinauto action implementations beyond click/type/scroll fallbacks.

## License

Licensed under the MIT License — see [LICENSE](LICENSE).
