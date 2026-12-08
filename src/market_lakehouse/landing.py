"""Landing zone: every API response saved as-is, one JSON file per call, written atomically.

    <landing>/<source>/<entity>/<fetched_at>.json

The envelope records what was asked (secrets removed) and when, so bronze can be rebuilt
from landing at any time without calling an API again.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


def utc_now() -> datetime:
    return datetime.now(UTC)


def stamp(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def safe_name(entity: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in entity)


def atomic_write_text(path: Path, text: str) -> None:
    """Write to a temp file in the same folder, fsync, then rename over the target.

    A crash leaves either the old file or the new one, never half a file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class LandingFile:
    path: Path
    source: str
    entity: str
    fetched_at: datetime
    request: dict
    payload: object

    @classmethod
    def read(cls, path: Path) -> LandingFile:
        env = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            path=path,
            source=env["source"],
            entity=env["entity"],
            fetched_at=datetime.fromisoformat(env["fetched_at"]),
            request=env.get("request", {}),
            payload=env["payload"],
        )


def write_landing(
    landing_dir: Path,
    source: str,
    entity: str,
    payload: object,
    request: dict | None = None,
    fetched_at: datetime | None = None,
) -> Path:
    fetched_at = fetched_at or utc_now()
    path = landing_dir / source / safe_name(entity) / f"{stamp(fetched_at)}.json"
    envelope = {
        "source": source,
        "entity": entity,
        "fetched_at": fetched_at.isoformat(),
        "request": request or {},
        "payload": payload,
    }
    atomic_write_text(path, json.dumps(envelope, separators=(",", ":")))
    return path


def list_landing(landing_dir: Path) -> list[Path]:
    if not landing_dir.exists():
        return []
    return sorted(p for p in landing_dir.glob("*/*/*.json") if not p.name.startswith("."))
