"""Load the small YAML contracts used by capture, fitting, and evaluation entrypoints."""
from __future__ import annotations

from pathlib import Path

from .hashing import load_mapping


def load(path: str | Path) -> dict:
    """Load a YAML config and require model, dataset, and seed keys."""

    config = load_mapping(path)
    for key in ("model", "dataset", "seed"):
        if key not in config:
            raise ValueError(f"missing required config key: {key}")
    return config
