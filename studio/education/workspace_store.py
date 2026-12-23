"""Content-addressed lesson drafts and atomic local JSON persistence.

A draft ID identifies the exact generated payload, not merely a topic or seed.
The local store detects corruption; it is not an authentication boundary.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from studio.io_utils import atomic_json, canonical_bytes, digest

_DRAFT_ID = re.compile(r"[0-9a-f]{64}\Z")
MAX_DRAFT_BYTES = 8 * 1024 * 1024

__all__ = ["DraftStore", "MAX_DRAFT_BYTES", "atomic_json", "canonical_bytes", "digest"]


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
