"""Shared canonical JSON serialization, hashing, and atomic local persistence."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_json(value: Any, *, ensure_ascii: bool = False) -> str:
    """Serialize *value* deterministically as a canonical JSON string (no NaN/Infinity)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )


def canonical_bytes(value: Any, *, ensure_ascii: bool = False) -> bytes:
    """Serialize *value* deterministically as UTF-8 JSON bytes (no NaN/Infinity)."""
    return canonical_json(value, ensure_ascii=ensure_ascii).encode("utf-8")


def digest(value: Any, *, ensure_ascii: bool = False) -> str:
    """Return the SHA-256 hex digest of ``canonical_bytes(value, ensure_ascii=ensure_ascii)``."""
    return hashlib.sha256(canonical_bytes(value, ensure_ascii=ensure_ascii)).hexdigest()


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
