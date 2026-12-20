# System Architecture — Real-Time Voice-Driven Computer-Use AI Agent

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    SC["1. Screen Capture (mss / Win32 / Synthetic)"] --> LFB["2. LatestFrameBuffer (capacity = 1)"]
    SC --> SFS["2. SmartFrameSelector (MAD / MSE / SSIM / dHash)"]
    SFS --> ED["3. EventDetector (Dialogs / Popups / Window)"]
    ED --> EQ["3. BoundedEventQueue (Priority / Aging / Coalesce / Deadline)"]
    LFB --> SCH["3. AdaptiveEventScheduler"]
    EQ --> SCH
    SCH --> PER["2. UnifiedUIDetector (DOM -> UIA -> OCR)"]
    PER --> MEM["4. SemanticEnvironmentMemory (In-Memory + SQLite)"]

    MIC["1. AudioCapture"] --> VAD["1. VoiceActivityDetector"] --> ASR["1. StreamingASRProvider"]
    ASR --> IM["6. InstructionManager (Versions / Cancellation / Irreversible Guard)"]
    ASR --> INT["6. IntentExtractor"]
    INT --> PREP["6. PredictivePreparer (PREDICTED -> PREPARED -> AUTHORIZED -> EXECUTABLE)"]
    INT --> CTX["5. ContextConsistencyManager (Ordinals / Deictics / Staleness)"]
    MEM --> CTX

    CTX --> CONF["7. ConfidenceManager"]
    CONF --> HRE["8. HybridReasoningEngine (Fast Path -> Cache -> Multimodal LLM)"]
    HRE --> PARSER["9. StreamingCommandParser + Pydantic v2 Schema"]
    PARSER --> VAL["10. CommandValidator (Live Target & Freshness Revalidation)"]
    VAL --> SAFE["10. ActionSafetyManager (Risk / Confirmation Queue / Tx Ledger)"]
    SAFE --> EXEC["11. SingleActionExecutor (Mutex Serialized: DOM -> UIA -> PyAutoGUI)"]
    EXEC --> VER["12. ClosedLoopVerifier (Observe -> Verify -> Safe Recovery)"]
    VER --> MEM
    UI["Web Console / Interactive CLI"] <--> ORCH["ComputerUseAgent Orchestrator + MetricsCollector (13)"]
```

## 2. Concurrency & Freshness Model

- **Producer-consumer decoupling:** `ScreenCapture` runs on its own background daemon thread and pushes into `LatestFrameBuffer` (capacity 1) and `AdaptiveEventScheduler`. It **never waits** for perception or LLM inference.
- **No unbounded queues:** `LatestFrameBuffer` overwrites stale unprocessed frames; `BoundedEventQueue` enforces a strict capacity limit (default 64) with priority eviction, coalescing, TTL expiry, priority aging, and approaching-deadline urgency; `SnapshotRingBuffer` retains at most 8 recent event frames.
- **Single executor mutex:** `SingleActionExecutor` wraps target revalidation, safety gating, transaction recording, and OS dispatch under a single `threading.Lock`, preventing concurrent conflicting mouse or keyboard actions.
- **Thread-local GDI capture:** `MssCaptureBackend` uses `threading.local()` so Windows GDI device contexts are created and released strictly on the capture thread, with automatic handle reset on transient `BitBlt` errors.

## 3. Memory Freshness & Separation

| Layer | Storage | Lifetime | Invalidation |
| --- | --- | --- | --- |
| Application capabilities & interaction history | SQLite (`storage/database.py`) | Persistent across runs | Updated on observation & action completion |
| Active window, URL, element hierarchy | In-memory (`SemanticEnvironmentMemory`) | Short (default `element_ttl_s = 2.0s`) | Bumps `state_version` on window/URL/element change |
| Screen coordinates | In-memory (`UIElement.bounds`) | Very short (`coord_ttl_s = 0.5s`) | Non-destructive `invalidate_coordinates()` forbids stale coordinate reuse |

## 4. Safety, Interruption & Recovery Guarantees

1. **Strict schema boundary:** `execution/command_schema.py` enforces Pydantic v2 `extra="forbid"`, strict integer types (rejecting `bool` as `int`), safe `command_id` charset, non-negative coordinates, `ALLOWED_ACTIONS` whitelist, recursive forbidden parameter keys (`shell`, `eval`, `exec`, `powershell`, `bash`, `script`, `subprocess`), `http(s)`-only URLs for `navigate_url`, `..` path-traversal rejection, and bounded `wait` durations.
2. **No partial execution:** `StreamingCommandParser` buffers incomplete JSON fragments until a complete, valid object parses (recovering cleanly past malformed leading braces and bounding buffer length); `PredictivePreparer` never promotes partial transcripts to `EXECUTABLE`.
3. **Instruction versioning:** Interruptions/corrections immediately supersede previous instruction versions. `CommandValidator` rejects any command whose `(instruction_id, instruction_version)` is no longer current, checks missing semantic targets on pointer + `type_text` actions, and blocks invalidated raw coordinates. Already-started side-effecting commands are tracked via `mark_irreversible_started()` so interruptions honestly report deferred cancellation rather than pretending to undo irreversible actions.
4. **Policy risk floor, confirmation & idempotency:** `ActionSafetyManager` enforces `max(cmd.risk_level, DEFAULT_ACTION_RISK[cmd.action])` so a model cannot downgrade high-risk actions (`move_file`, `delete_file`, `send_email`, `install_software`, `submit_sensitive`) below confirmation policy. `was_potentially_executed()` blocks duplicate replay of already-started command IDs.
5. **Control console hardening:** `AgentWebConsole` restricts binding to loopback by default, enforces per-session random `X-Agent-Token` headers and same-origin `Origin` checks on `/api/*`, caps POST bodies at 64 KB, and renders confirmation UI via DOM APIs without inline `onclick` string interpolation.
6. **Closed-loop verification & honest live execution:** `ClosedLoopVerifier.execute_with_recovery()` observes post-action state after every execution, retries only safe non-side-effecting actions up to `max_safe_retries`, and returns `CHECK_SIDE_EFFECT_FIRST` instead of blindly retrying side-effecting commands. Unimplemented live OS actions raise `NotImplementedError` rather than falsely reporting `"executed"`.

## 5. Repository Module Map

| Directory | Responsibility |
| --- | --- |
| `agent/` | Unified `ComputerUseAgent` orchestrator |
| `capture/` | Screen capture (`mss`, Win32 GDI, synthetic), capacity-1 `LatestFrameBuffer`, `SnapshotRingBuffer`, audio capture & synthetic PCM |
| `config/` | `.env` + environment settings (`settings.py`), event priorities & action risk policies (`policies.py`) |
| `execution/` | Pydantic v2 command schema, streaming JSON parser, pre-exec validator, safety & confirmation gate, mutex executor, closed-loop recovery |
| `intelligence/` | Environment state, semantic memory, context consistency, intent extractor, instruction versioning, confidence manager, predictive preparer |
| `monitoring/` | Logging, percentile metrics & resource sampling, reproducible FIFO/Latest/Hybrid & behavioral benchmark suite |
| `perception/` | Unified UI schema, smart frame selector, event detector, Windows UIA / Playwright DOM / PaddleOCR adapters |
| `reasoning/` | Deterministic fast path, state-versioned cache, provider-independent LLM interface (Mock, Gemini, OpenAI), hybrid planner |
| `scheduler/` | Aging & deadline event policy, bounded priority event queue, adaptive event scheduler |
| `storage/` | SQLite persistence & memory repository |
| `ui/` | Local HTTP web control console (`AgentWebConsole`) |
| `voice/` | VAD (WebRTC / Silero / energy), streaming ASR providers (Mock, Deepgram, Whisper), interruption classifier |
| `tests/` | `unit/`, `integration/`, `reliability/`, and `benchmark/` automated pytest suites |
