# Architecture Overview

```mermaid
flowchart TD
    SC[Screen Capture 30 FPS] --> LFB["LatestFrameBuffer (cap=1)"]
    SC --> SFS[Smart Frame Selection]
    SFS --> ED[Event Detector]
    ED --> EQ["Bounded Event Queue (priority/aging/coalesce)"]
    LFB --> SCH[Adaptive Event Scheduler]
    EQ --> SCH
    SCH --> PER["Unified Perception (DOM -> UIA -> OCR)"]
    PER --> MEM["Semantic Memory (In-Memory + SQLite)"]

    MIC[Audio Capture] --> VAD[VAD] --> ASR[Streaming ASR]
    ASR --> IM[Instruction Manager & Versioning]
    ASR --> INT[Intent Extractor]
    INT --> CTX[Context Consistency Manager]
    MEM --> CTX

    CTX --> CONF[Confidence Manager]
    CONF --> HRE["Hybrid Reasoning (Fast Path / Cache / AI)"]
    HRE --> PARSER[Streaming Command Parser]
    PARSER --> VAL[Command Validator & Revalidation]
    VAL --> SAFE[Action Safety & Transaction Manager]
    SAFE --> EXEC[Single Action Executor]
    EXEC --> VER[Closed-Loop Verifier & Recovery]
    VER --> MEM
```

## Module Map

| Layer | Modules |
| --- | --- |
| Input | `capture/screen.py`, `capture/audio.py`, `voice/vad.py`, `voice/speech_recognition.py` |
| Buffering & Scheduling | `capture/frame_buffer.py`, `perception/frame_selector.py`, `perception/event_detector.py`, `scheduler/*` |
| Environment & Memory | `perception/vision.py`, `accessibility.py`, `browser_dom.py`, `ocr.py`, `ui_detector.py`, `storage/*`, `intelligence/semantic_memory.py` |
| Voice & Context | `voice/interruption.py`, `intelligence/intent.py`, `instruction_manager.py`, `context_manager.py`, `confidence.py`, `predictor.py` |
| Reasoning | `reasoning/fast_path.py`, `cache.py`, `model.py`, `planner.py`, `prompts.py` |
| Execution & Recovery | `execution/command_schema.py`, `command_parser.py`, `validator.py`, `safety_manager.py`, `controller.py`, `recovery.py` |
| Telemetry | `monitoring/logger.py`, `metrics.py`, `benchmark.py` |
