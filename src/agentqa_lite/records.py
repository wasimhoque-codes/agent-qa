from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    import fcntl
except ImportError:  # pragma: no cover - project targets Unix/Docker research hosts
    fcntl = None  # type: ignore[assignment]


class JSONLDecodeError(ValueError):
    pass


class AppendOnlyJSONL:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        self.append_many([record])

    def append_many(self, records: Iterable[dict[str, Any]]) -> None:

        values = list(records)
        if not values:
            return
        encoded = "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in values
        )
        with self.path.open("a", encoding="utf-8") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise JSONLDecodeError(
                        f"invalid JSON on {self.path}:{line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise JSONLDecodeError(
                        f"expected object on {self.path}:{line_number}"
                    )
                records.append(value)
        return records

    def find_last(self, predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any] | None:
        for record in reversed(self.read_all()):
            if predicate(record):
                return record
        return None

    def __iter__(self) -> Iterable[dict[str, Any]]:
        return iter(self.read_all())
