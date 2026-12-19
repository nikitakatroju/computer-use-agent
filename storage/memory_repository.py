"""Repository wrapper around SQLiteDatabase for semantic memory persistence."""

from __future__ import annotations

from typing import Any

from storage.database import SQLiteDatabase


class MemoryRepository:
    """Persists interaction outcomes and state transition logs."""

    def __init__(self, db: SQLiteDatabase | None = None) -> None:
        self.db = db or SQLiteDatabase(":memory:")

    def log_action(
        self,
        action: str,
        status: str,
        instruction_id: str = "",
        instruction_version: int = 0,
        command_id: str = "",
        target: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
    ) -> None:
        self.db.record_interaction(
            action=action,
            status=status,
            instruction_id=instruction_id,
            instruction_version=instruction_version,
            command_id=command_id,
            target=target,
            outcome=outcome,
        )

    def get_recent_actions(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.db.recent_interactions(limit=limit)

    def log_state(
        self,
        state_version: int,
        active_window: str,
        application: str,
        url: str,
        element_count: int,
    ) -> None:
        self.db.record_snapshot(state_version, active_window, application, url, element_count)

    def save_app_capabilities(self, app_name: str, capabilities: list[str]) -> None:
        self.db.upsert_app_capabilities(app_name, capabilities)
