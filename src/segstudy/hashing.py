"""SHA-256 helpers: the one way this study fingerprints files, text and image-id lists.

Every MLflow run records the hashes of what it used (spec §8), so a reader can check that two runs saw the
same weights, manifest and images. ``ids_sha256`` fingerprints a set of image ids independently of order,
which is how a run proves which train, validation or test images it touched (spec §5.5, row 6).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes, read in chunks."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_text(text: str) -> str:
    """Hex SHA-256 of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    """Hex SHA-256 of the sorted ids joined by newlines: equal for the same set in any order."""
    return sha256_text("\n".join(sorted(ids)))
