# Benchmark Report — Real-Time Voice-Driven Computer-Use AI Agent

All measurements below are **actual experimental results** collected on this machine, separated explicitly into **synthetic discrete-event simulation**, **real wall-clock threaded execution**, **live Windows hardware screen capture**, and **offline mock behavioral evaluation**.

## 1. Test Hardware & Environment

| Property | Measured Value |
| --- | --- |
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64) |
| Logical CPU Cores | 18 |
| System RAM | 15.53 GB |
| Python Runtime | Python 3.14.7 (`.venv`) |
| Installed Core Packages | `pydantic 2.14.4`, `numpy 2.5.5`, `mss 10.2.0`, `psutil 7.2.2`, `pytest 9.2.0` |

## 2. Synthetic Discrete-Event Async Buffering Benchmark

**Command:** `python main.py benchmark --frames 180 --capture-fps 30 --perception-fps 2 --realtime`  
**Methodology:** 180 pre-generated frames arriving at 30 FPS (`t = i / 30`) consumed by an independent 2 FPS perception clock (12 ticks) with deterministic asynchronous phase jitter (`[0.15, 0.95]` of a capture frame period, seed 42) so frame age reflects realistic inter-frame arrival offset rather than artificial `0.0000 s` synchronous reads. 12 single-frame transient events (dialogs, popups, window switches, navigations) are injected between consumer ticks.

| Strategy | Avg Age (s) | p50 Age (s) | p95 Age (s) | Max Age (s) | Peak Q | Traced Mem (MB)* | Avg Ingest (us) | Events Seen | Miss Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FIFO (Baseline A)** | 3.0820 | 3.0926 | 5.3901 | 5.6500 | 169 | 0.0041 | 1.2 | 1 / 12 | 91.7% |
| **Latest Frame (Baseline B)** | 0.0181 | 0.0143 | 0.0383 | 0.0500 | 1 | 0.0017 | 1.0 | 0 / 12 | 100.0% |
| **Hybrid (Latest + Events)** | **0.0181** | **0.0143** | **0.0383** | **0.0500** | **4** | 0.1150 | 298.0 | **12 / 12** | **0.0%** |

*\*Traced memory note:* Frames are pre-allocated once and shared across strategies to isolate buffer/scheduler allocations. On a live 1080p BGRA stream (~8.3 MB/frame), FIFO's peak queue of 169 frames retains ~1.4 GB of stale pixel buffers vs. 1 frame (~8.3 MB) in `LatestFrameBuffer` plus up to 8 snapshots in `SnapshotRingBuffer`.

## 3. Real Wall-Clock Threaded Benchmark (OS Producer/Consumer Threads)

**Methodology:** Real 30 FPS producer thread pushing synthetic frames and 3 transient error popups over **1.5 s** wall-clock time while a separate 2 FPS consumer loop polls on wall-clock `time.perf_counter()` timers.

| Strategy | Avg Age (s) | p50 Age (s) | p95 Age (s) | Max Age (s) | Peak Q | Events Seen | Miss Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FIFO (Baseline A)** | 0.9666 | 0.9666 | 1.3865 | 1.4332 | 43 | 0 / 3 | 100.0% |
| **Latest Frame (Baseline B)** | 0.0325 | 0.0326 | 0.0327 | 0.0327 | 1 | 0 / 3 | 100.0% |
| **Hybrid (Latest + Events)** | **0.0327** | **0.0326** | **0.0328** | **0.0328** | **5** | **3 / 3** | **0.0%** |

## 4. Real Hardware Measurement: Live Windows Desktop Capture (`mss`, 5s)

**Command:** `python main.py capture --duration 5 --backend auto --target-fps 30 --perception-fps 2`

| Metric | Measured Value |
| --- | --- |
| Capture Backend | `mss` (thread-local Windows GDI `BitBlt`, raw BGRA) |
| Capture Duration | 5.255 s |
| Frames Captured | 83 frames (**16.48 FPS** actual on host display) |
| Capture Failures | **0** |
| LatestFrameBuffer Capacity | 1 (72 frames overwritten, 10 packages consumed) |
| Smart Frame Selection Rate | 3.61% (96.39% of static desktop frames skipped) |
| Frame Age at 2 FPS Consumer | mean **0.0315 s**, p50 **0.0306 s**, p95 **0.0571 s**, max **0.0590 s** |
| Peak Event Queue Depth | 1 / 64 |
| Process RSS Memory | 173.86 MB |

**Hardware finding:** Full-screen Windows GDI `BitBlt` via `mss` on this HiDPI monitor measured **16.48 FPS** (not 30 FPS). Sustained 30+ FPS live desktop capture on Windows requires DXGI Desktop Duplication (e.g., `dxcam`).

## 5. Offline Mock Behavioral & Reliability Benchmarks

**Methodology:** `trials = 10` (50 tasks total across synthetic audio VAD→ASR, ordinal selection, multi-step AI search planning, folder creation, scrolling, mid-sentence interruption, stale-target rejection, and flaky-observer safe retry). All latency percentiles are computed over **raw per-task samples** (`n = 70` task timings, `n = 10` interruptions). Every task outcome — including the audio-driven task — is verified against the returned orchestrator status.

| Metric | Measured Value |
| --- | --- |
| Speech-to-Action Latency (`n = 70`) | mean **0.298 ms**, p50 **0.182 ms**, p95 **0.982 ms**, p99 **1.610 ms** |
| Instruction-to-First-Action Latency (`n = 70`) | mean **0.182 ms**, p50 **0.137 ms**, p95 **0.338 ms**, p99 **0.413 ms** |
| Task Completion Latency (`n = 70`) | mean **0.566 ms**, p50 **0.427 ms**, p95 **1.058 ms**, p99 **1.561 ms** |
| Interruption Response Latency (`n = 10`) | mean **0.584 ms**, p50 **0.420 ms**, p95 **1.150 ms** |
| Obsolete Commands Executed After Interruption | **0** |
| Stale-Target Rejection Rate (`n = 10`) | **100.0%** (10 / 10) |
| Fast-Path Calls vs. AI Model Calls | 60 fast-path / 10 AI model calls (**0.20** avg model calls/task) |
| Verified Task Success Rate | **100.0%** (50 / 50) |
| Safe Recovery Success Rate | **100.0%** (10 / 10) |

## 6. Limitations

- **Offline mock inference & ASR:** Section 5 latencies measure **local pipeline overhead only** (`MockStreamingASR` + `MockReasoningModel` + `EXECUTOR_DRY_RUN=true`). Enabling cloud ASR (`Deepgram`/`Whisper`) and multimodal LLMs (`Gemini`/`OpenAI`) adds external network and inference latency (typically 300 ms–2,500 ms).
- **No live destructive OS operations in benchmarks:** All automated benchmarks run in `dry_run=True` to avoid modifying host files or windows.
- **Reproducibility:** Run `python main.py benchmark --frames 180 --capture-fps 30 --perception-fps 2 --realtime` to regenerate `benchmark_results/latest.json` (gitignored).
