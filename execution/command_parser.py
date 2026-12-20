"""Streaming structured command parser that never emits incomplete or malformed JSON."""

from __future__ import annotations

import json
from typing import Any

from execution.command_schema import CommandSchemaError, StructuredCommand


class StreamingCommandParser:
    """Accumulates streamed model chunks and extracts only complete validated commands."""

    def __init__(self, max_buffer_chars: int = 524_288) -> None:
        self._buffer = ""
        self.max_buffer_chars = max_buffer_chars
        self.rejected_count = 0
        self.accepted_count = 0

    def reset(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[StructuredCommand]:
        """Append a streamed text chunk and return any complete, valid commands found."""
        self._buffer += chunk
        if len(self._buffer) > self.max_buffer_chars:
            # Cap buffer against runaway non-JSON stream output.
            self._buffer = self._buffer[-self.max_buffer_chars :]
            self.rejected_count += 1
        commands: list[StructuredCommand] = []
        decoder = json.JSONDecoder()

        idx = 0
        length = len(self._buffer)
        consumed_up_to = 0

        while idx < length:
            ch = self._buffer[idx]
            if ch not in "{[":
                idx += 1
                continue
            try:
                obj, end_idx = decoder.raw_decode(self._buffer, idx)
            except json.JSONDecodeError as exc:
                # If failure occurred before end of buffer (malformed closed fragment like {bad}),
                # skip past this opening brace so subsequent valid JSON objects aren't starved.
                if exc.pos < length - 1 and self._buffer[idx + 1 :].find("}") != -1:
                    self.rejected_count += 1
                    idx += 1
                    consumed_up_to = idx
                    continue
                # Truly incomplete streamed JSON object/array; keep buffering from idx.
                break

            consumed_up_to = end_idx
            idx = end_idx
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                try:
                    commands.append(StructuredCommand.from_dict(item))
                    self.accepted_count += 1
                except CommandSchemaError:
                    self.rejected_count += 1

        if consumed_up_to > 0:
            self._buffer = self._buffer[consumed_up_to:]
        return commands

    def parse_payload(self, payload: str | list[dict[str, Any]] | dict[str, Any]) -> list[StructuredCommand]:
        """Parse a complete payload (string JSON or already-decoded dicts)."""
        if isinstance(payload, str):
            self.reset()
            return self.feed(payload)
        items = payload if isinstance(payload, list) else [payload]
        commands: list[StructuredCommand] = []
        for item in items:
            try:
                commands.append(StructuredCommand.from_dict(item))
                self.accepted_count += 1
            except CommandSchemaError:
                self.rejected_count += 1
        return commands

    @property
    def has_incomplete_data(self) -> bool:
        return bool(self._buffer.strip())
