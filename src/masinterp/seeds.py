"""Stable seeds: the same keys give the same seed on every run and platform."""

from __future__ import annotations

import hashlib
import json


def derive_seed(base_seed: int, *keys: object) -> int:
    """64-bit seed from a base seed and keys (same function as in the phase-1 notebook)."""
    digest = hashlib.sha256(json.dumps([base_seed, *keys], default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")
