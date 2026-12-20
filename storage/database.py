"""SQLite persistence layer for environment snapshots and interaction history."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class SQLiteDatabase:
    """Thread-safe lightweight SQLite wrapper (zero external deps)."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    instruction_id TEXT,
                    instruction_version INTEGER,
                    command_id TEXT,
                    action TEXT NOT NULL,
                    target_json TEXT,
                    status TEXT NOT NULL,
                    outcome_json TEXT
                );

                CREATE TABLE IF NOT EXISTS app_capabilities (
                    app_name TEXT PRIMARY KEY,
                    capabilities_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS state_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state_version INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    active_window TEXT,
                    application TEXT,
                    url TEXT,
                    element_count INTEGER NOT NULL
                );
                """
            )
            self._conn.commit()

    def record_interaction(
        self,
        action: str,
        status: str,
        instruction_id: str = "",
        instruction_version: int = 0,
        command_id: str = "",
        target: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO interactions
                    (timestamp, instruction_id, instruction_version, command_id, action, target_json, status, outcome_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    instruction_id,
                    instruction_version,
                    command_id,
                    action,
                    json.dumps(target or {}),
                    status,
                    json.dumps(outcome or {}),
                ),
            )
            self._conn.commit()

    def recent_interactions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM interactions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "instruction_id": r["instruction_id"],
                    "instruction_version": r["instruction_version"],
                    "command_id": r["command_id"],
                    "action": r["action"],
                    "target": json.loads(r["target_json"] or "{}"),
                    "status": r["status"],
                    "outcome": json.loads(r["outcome_json"] or "{}"),
                }
            )
        return result

    def upsert_app_capabilities(self, app_name: str, capabilities: list[str]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO app_capabilities (app_name, capabilities_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(app_name) DO UPDATE SET
                    capabilities_json=excluded.capabilities_json,
                    updated_at=excluded.updated_at
                """,
                (app_name, json.dumps(capabilities), time.time()),
            )
            self._conn.commit()

    def record_snapshot(
        self,
        state_version: int,
        active_window: str,
        application: str,
        url: str,
        element_count: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO state_snapshots (state_version, timestamp, active_window, application, url, element_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (state_version, time.time(), active_window, application, url, element_count),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
