# computer-use-agent

A real-time, voice-driven computer-use AI agent with adaptive screen perception, context-aware reasoning, and reliable action execution.

Built as a modular Python architecture implementing a freshness-aware, event-driven computer-use pipeline with structured command validation, safety gating, single-executor coordination, and closed-loop verification.

## Architecture (13 Logical Subsystems)

See [ARCHITECTURE.md](ARCHITECTURE.md) for the end-to-end component flow.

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

## Configuration & Dependencies

- Copy `.env.example` to `.env` when configuring optional providers or tuning runtime parameters. Never commit `.env` or API keys.
- The core architecture and benchmarks run on **Python 3.11+ stdlib** (including a native Windows Win32 GDI `BitBlt` screen-capture fallback).
- Optional phase-by-phase dependencies (`mss`, `numpy`, `opencv-python`, `psutil`, `pywinauto`, `playwright`, `paddleocr`, `sounddevice`, `webrtcvad`, `pyautogui`, and model SDKs) are listed in `requirements.txt` and should be installed only as each phase is enabled.

## Quick Start

```powershell
# Run Phase 1 screen capture loop (3s at 30 FPS capture / 2 FPS perception)
python main.py capture --duration 3 --backend auto

# Run end-to-end 13-subsystem dry-run walkthrough
python main.py demo

# Run FIFO vs Latest Frame vs Hybrid Event Scheduler benchmark
python main.py benchmark --frames 120 --capture-fps 30 --perception-fps 2
```

## Non-Negotiable Architectural Principles

- Adaptive perception: continuous screen capture does not send every frame to an AI model.
- Capacity-1 `LatestFrameBuffer` for ordinary frames (no unbounded FIFO backlog).
- Separate `BoundedEventQueue` + `SnapshotRingBuffer` to preserve transient popups, dialogs, and window switches.
- Prefer semantic element locators with immediate pre-execution target revalidation.
- `StreamingCommandParser` rejects incomplete/malformed JSON and unknown actions.
- Strict separation of prediction and execution: `PREDICTED -> PREPARED -> AUTHORIZED -> EXECUTABLE`.
- Single mutex-serialized `SingleActionExecutor` owns mouse and keyboard control.
- Side-effecting actions require confirmation and are never blindly retried.

## License

Licensed under the MIT License — see [LICENSE](LICENSE).
