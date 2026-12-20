"""Benchmark verification tests ensuring FIFO vs Latest vs Hybrid invariants hold."""

from __future__ import annotations

from monitoring.benchmark import run_full_benchmark_suite


def test_benchmark_suite_invariants():
    report = run_full_benchmark_suite(total_frames=120, capture_fps=30.0, perception_fps=2.0, behavioral_trials=3)
    by_name = {r["strategy"]: r for r in report["frame_buffering"]["results"]}
    fifo = by_name["FIFO (Baseline A)"]
    latest = by_name["Latest Frame (Baseline B)"]
    hybrid = by_name["Hybrid (Latest + Events)"]

    # FIFO accumulates massive backlog and high frame age.
    assert fifo["peak_queue_size"] > 50
    assert fifo["avg_frame_age_s"] > 1.0

    # Latest Frame stays completely fresh (queue=1, ~0s age), but misses transient popups.
    assert latest["peak_queue_size"] == 1
    assert latest["avg_frame_age_s"] < 0.05
    assert latest["event_miss_rate"] > 0.5

    # Hybrid maintains fresh frames AND preserves transient events!
    assert hybrid["avg_frame_age_s"] < 0.05
    assert hybrid["event_miss_rate"] < latest["event_miss_rate"]
    assert hybrid["transient_events_observed"] == hybrid["transient_events_injected"]

    # Behavioral safety/reliability invariants.
    beh = report["behavioral"]
    assert beh["obsolete_commands_executed"] == 0
    assert beh["stale_target_rejection_rate"] == 1.0
    assert beh["recovery_success_rate"] == 1.0
