"""Tiny JSON state file: where each ingest left off. Losing it only costs a re-fetch."""

from __future__ import annotations

import json
from pathlib import Path

from .landing import atomic_write_text


class State:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    def set(self, key: str, value: str) -> None:
        self.data[key] = value
        atomic_write_text(self.path, json.dumps(self.data, indent=2, sort_keys=True))
