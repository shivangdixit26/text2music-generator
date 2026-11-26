"""
samples_db.py - read and write samples/metadata.json.

metadata.json is a list with one entry per generated clip, for example:
    {"file": "musicgen/jazz_seed0.wav", "model": "musicgen", "prompt_id": 6,
     "genre": "Jazz", "prompt": "...", "seed": 0, "duration_s": 10,
     "sample_rate": 32000, "generation_time_s": 9.8, "device": "cuda", ...}
"""

import json
import os
from pathlib import Path

import config


def load_metadata(path: Path = None) -> list:
    """All clip entries, or an empty list if nothing has been generated yet."""
    path = Path(path or config.SAMPLES_METADATA)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_metadata(entries: list, path: Path = None) -> None:
    """Write the metadata safely: write a temporary file first, then rename it."""
    path = Path(path or config.SAMPLES_METADATA)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    os.replace(tmp, path)


def clip_path(entry: dict, samples_dir: Path = None) -> Path:
    """Absolute path of a clip's WAV file."""
    return Path(samples_dir or config.SAMPLES_DIR) / entry["file"]


def find(entries: list, **conditions) -> list:
    """Entries whose fields equal all the given values, e.g. find(m, model='musicgen', seed=0)."""
    return [e for e in entries if all(e.get(k) == v for k, v in conditions.items())]


def upsert(entries: list, new_entry: dict) -> list:
    """Replace the entry with the same 'file', or append it."""
    kept = [e for e in entries if e["file"] != new_entry["file"]]
    kept.append(new_entry)
    return kept
