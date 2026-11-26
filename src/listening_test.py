"""
listening_test.py - blind listening test (report Step 5).

Protocol (the OVL/REL protocol used in the published evaluations):
  1. Five prompts are chosen (prompts.LISTENING_TEST_PROMPT_IDS).
  2. For each prompt, the seed-0 clip of MusicGen and of AudioLDM 2 are taken
     (10 clips), shuffled with a fixed seed and renamed "Clip A", "Clip B", ...
     The listener is NOT told which model made which clip.
  3. The listener rates every clip from 1 to 5 for
        OVL - overall quality, and
        REL - relevance to the text prompt.
  4. Ratings are appended to results/ratings.csv with the listener's name and a timestamp.
  5. Results are aggregated per model: mean +/- 95% confidence interval and the number of listeners.
"""

import csv
import random
import string
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
import prompts
from src import samples_db
from src.metrics import mean_ci95
from src.plot_style import INK_SECONDARY, MODEL_COLORS, label_bars, plt, style_axes

SHUFFLE_SEED = 42           # fixed, so every listener sees the same order
SEED_USED = 0               # which generated seed is used for the test
TEST_MODELS = ("musicgen", "audioldm2")
CSV_FIELDS = ["timestamp", "listener", "clip_id", "prompt_id", "genre", "model",
              "seed", "file", "ovl", "rel"]


def build_session(metadata: list, prompt_ids=prompts.LISTENING_TEST_PROMPT_IDS,
                  seed_used: int = SEED_USED, shuffle_seed: int = SHUFFLE_SEED) -> list:
    """
    Choose the clips for the test, shuffle them and give them neutral names.
    Returns a list of dicts: clip_id, prompt_id, genre, prompt, model, seed, file.
    """
    chosen = [e for e in metadata
              if e.get("prompt_id") in prompt_ids and e.get("seed") == seed_used
              and e.get("model") in TEST_MODELS]
    chosen.sort(key=lambda e: (e["prompt_id"], e["model"]))   # deterministic before shuffling
    random.Random(shuffle_seed).shuffle(chosen)

    session = []
    for letter, entry in zip(string.ascii_uppercase, chosen):
        session.append({
            "clip_id": f"Clip {letter}",
            "prompt_id": entry["prompt_id"],
            "genre": entry["genre"],
            "prompt": entry["prompt"],
            "model": entry["model"],          # hidden from the listener until they submit
            "seed": entry["seed"],
            "file": entry["file"],
        })
    return session


def public_view(session: list) -> list:
    """What the listener may see: clip name, prompt and audio path - but NOT the model."""
    return [{"clip_id": c["clip_id"], "prompt": c["prompt"],
             "path": str(samples_db.clip_path(c))} for c in session]


def reveal(session: list) -> pd.DataFrame:
    """After submitting: which clip came from which model."""
    return pd.DataFrame([{"Clip": c["clip_id"], "Genre": c["genre"],
                          "Model": config.MODEL_NAMES[c["model"]]} for c in session])


def save_ratings(listener: str, session: list, ovl: list, rel: list,
                 path: Path = None) -> int:
    """
    Append one listener's ratings to the CSV. `ovl[i]` and `rel[i]` belong to
    session[i]. Every rating must be a whole number from 1 to 5.
    Returns the number of rows written.
    """
    path = Path(path or config.RATINGS_CSV)
    listener = (listener or "").strip()
    if not listener:
        raise ValueError("Please enter a listener name or ID.")
    if len(ovl) != len(session) or len(rel) != len(session):
        raise ValueError("Every clip needs both an OVL and a REL rating.")
    for value in list(ovl) + list(rel):
        if value is None or int(value) != value or not 1 <= int(value) <= 5:
            raise ValueError("Ratings must be whole numbers from 1 to 5.")

    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    stamp = datetime.now().isoformat(timespec="seconds")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        for clip, o, r in zip(session, ovl, rel):
            writer.writerow({"timestamp": stamp, "listener": listener, "clip_id": clip["clip_id"],
                             "prompt_id": clip["prompt_id"], "genre": clip["genre"],
                             "model": clip["model"], "seed": clip["seed"], "file": clip["file"],
                             "ovl": int(o), "rel": int(r)})
    return len(session)


def load_ratings(path: Path = None) -> pd.DataFrame:
    """All ratings collected so far (empty DataFrame if none)."""
    path = Path(path or config.RATINGS_CSV)
    if not path.exists():
        return pd.DataFrame(columns=CSV_FIELDS)
    return pd.read_csv(path)


def aggregate(ratings: pd.DataFrame) -> pd.DataFrame:
    """Per model: number of listeners and ratings, mean and 95% CI of OVL and REL."""
    rows = []
    for model in TEST_MODELS:
        sub = ratings[ratings["model"] == model] if len(ratings) else ratings
        ovl_mean, ovl_ci = mean_ci95(sub["ovl"]) if len(sub) else (np.nan, np.nan)
        rel_mean, rel_ci = mean_ci95(sub["rel"]) if len(sub) else (np.nan, np.nan)
        rows.append({
            "model": model,
            "Model": config.MODEL_NAMES[model],
            "listeners": int(sub["listener"].nunique()) if len(sub) else 0,
            "ratings": int(len(sub)),
            "OVL mean": round(ovl_mean, 2) if ovl_mean == ovl_mean else np.nan,
            "OVL 95% CI": round(ovl_ci, 2) if ovl_ci == ovl_ci else np.nan,
            "REL mean": round(rel_mean, 2) if rel_mean == rel_mean else np.nan,
            "REL 95% CI": round(rel_ci, 2) if rel_ci == rel_ci else np.nan,
        })
    return pd.DataFrame(rows)


def plot_aggregate(summary: pd.DataFrame, title: str = None):
    """Grouped bars: OVL and REL per model, with 95% confidence intervals."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    n_listeners = int(summary["listeners"].max()) if len(summary) else 0
    if n_listeners == 0:
        ax.text(0.5, 0.5, "No ratings yet - be the first listener!", ha="center", va="center",
                transform=ax.transAxes, color=INK_SECONDARY)
        ax.set_axis_off()
        return fig

    metrics_ = ["OVL", "REL"]
    x = np.arange(len(metrics_))
    width = 0.32
    for i, (_, row) in enumerate(summary.iterrows()):
        means = [row["OVL mean"], row["REL mean"]]
        cis = [row["OVL 95% CI"], row["REL 95% CI"]]
        cis = [0.0 if c != c else c for c in cis]              # NaN (1 rating) -> no error bar
        bars = ax.bar(x + (i - 0.5) * (width + 0.03), means, width, yerr=cis, capsize=3,
                      color=MODEL_COLORS[row["model"]], label=row["Model"],
                      error_kw={"elinewidth": 1, "ecolor": INK_SECONDARY})
        label_bars(ax, bars, "{:.2f}", errors=cis)
    ax.set_xticks(x, ["OVL (overall quality)", "REL (relevance to prompt)"])
    ax.set_ylim(0, 5.6)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Mean rating (1-5)")
    ax.set_title(title or f"Blind listening test - measured in this project "
                          f"({n_listeners} listener{'s' if n_listeners != 1 else ''}, 95% CI)")
    style_axes(ax, "y")
    ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    return fig
