"""Content-addressed lesson drafts and atomic local JSON persistence.

A draft ID identifies the exact generated payload, not merely a topic or seed.
The local store detects corruption; it is not an authentication boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_DRAFT_ID = re.compile(r"[0-9a-f]{64}\Z")
MAX_DRAFT_BYTES = 8 * 1024 * 1024


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    """Publish complete JSON or leave the previous file intact, including on Windows."""
    data = canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class DraftStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, draft_id: str) -> Path:
        if not isinstance(draft_id, str) or not _DRAFT_ID.fullmatch(draft_id):
            raise ValueError("Invalid lesson draft ID.")
        return self.root / (draft_id + ".json")

    def put(self, payload: dict[str, Any]) -> str:
        data = canonical_bytes(payload)
        if len(data) > MAX_DRAFT_BYTES:
            raise ValueError("Lesson draft exceeds local size limit.")
        draft_id = hashlib.sha256(data).hexdigest()
        path = self._path(draft_id)
        if path.exists():
            self.get(draft_id)
        else:
            atomic_json(path, payload)
        return draft_id

    def get(self, draft_id: str) -> dict[str, Any]:
        path = self._path(draft_id)
        with path.open("rb") as stream:
            data = stream.read(MAX_DRAFT_BYTES + 1)
        if len(data) > MAX_DRAFT_BYTES:
            raise ValueError("Lesson draft exceeds local size limit.")
        if hashlib.sha256(data).hexdigest() != draft_id:
            raise ValueError("Lesson draft was modified or corrupted; generate a new preview.")
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Invalid lesson draft payload.")
        return payload
