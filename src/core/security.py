"""Text hashing & allowlisted artifact safety helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.core.errors import InvalidRequestError

ALLOWED_ARTIFACTS: frozenset[str] = frozenset(
    {
        "qwk_agreement.png",
        "fairness_gaps.png",
        "adversarial_deltas.png",
        "eval_report.json",
    }
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def safe_artifact_path(artifacts_dir: Path, filename: str) -> Path:
    if filename not in ALLOWED_ARTIFACTS or "/" in filename or "\\" in filename or ".." in filename:
        raise InvalidRequestError("Artifact filename not allowed.", details={"allowed": sorted(ALLOWED_ARTIFACTS)})
    base = artifacts_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise InvalidRequestError("Invalid artifact path.")
    return target
