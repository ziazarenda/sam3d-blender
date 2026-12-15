"""Helpers shared by the model download scripts."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    """The lowercase hex SHA-256 of a file, read in one megabyte chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def safe_target(dest: Path, rel_path: str) -> Path:
    """Resolves a manifest path and rejects escapes from ``dest``."""
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise RuntimeError(f"manifest path must be relative: {rel_path!r}")
    resolved_dest = Path(dest).resolve()
    target = (resolved_dest / candidate).resolve()
    try:
        target.relative_to(resolved_dest)
    except ValueError as exc:
        raise RuntimeError(
            f"manifest path escapes the destination: {rel_path!r}"
        ) from exc
    return target
