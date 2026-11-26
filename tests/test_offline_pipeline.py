"""
Offline tests of everything around the models, on SYNTHETIC test data.

A fake sample set (short sine tones, NOT model outputs) is written to a
temporary folder, and config is pointed at it, so nothing here ever touches
the real samples/ or results/ folders. No model is loaded.

Covers: listening test (shuffle, hide model, save, aggregate, plot),
evaluate.summarize, the measured charts, and the Gradio app's tab functions.
"""

import json

import numpy as np
import pandas as pd
import pytest

import config
import prompts
from src import audio_utils, figures, listening_test, samples_db

SEEDS = [0, 1]


def tone(freq: float, sr: int, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    """A temporary samples/ + results/ folder with synthetic clips and metadata."""
    samples, results = tmp_path / "samples", tmp_path / "results"
    monkeypatch.setattr(config, "SAMPLES_DIR", samples)
    monkeypatch.setattr(config, "SAMPLES_METADATA", samples / "metadata.json")
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    monkeypatch.setattr(config, "FIGURES_DIR", results / "figures")
    monkeypatch.setattr(config, "RATINGS_CSV", results / "ratings.csv")

    entries = []
    for p in prompts.PROMPTS:
        for model, sr in (("musicgen", 32000), ("audioldm2", 16000)):
            for seed in SEEDS:
                rel = f"{model}/{p['slug']}_seed{seed}.wav"
                audio_utils.save_wav(samples / rel, tone(220 + 20 * p["id"] + seed, sr), sr)
                entries.append({"file": rel, "model": model, "prompt_id": p["id"], "genre": p["genre"],
                                "slug": p["slug"], "indian": p["indian"], "prompt": p["prompt"], "seed": seed,
                                "duration_s": 2.0, "sample_rate": sr, "generation_time_s": 1.0 + seed,
                                "device": "test", "device_name": "synthetic test data"})
    samples_db.save_metadata(entries)
    return entries


def test_listening_session_is_blind_and_deterministic(fake_project):
    s1 = listening_test.build_session(samples_db.load_metadata())
    s2 = listening_test.build_session(samples_db.load_metadata())
    assert len(s1) == 2 * len(prompts.LISTENING_TEST_PROMPT_IDS)            # 5 prompts x 2 models
    assert [c["clip_id"] for c in s1] == [f"Clip {c}" for c in "ABCDEFGHIJ"]
    assert [c["file"] for c in s1] == [c["file"] for c in s2]                # fixed shuffle seed
    assert {c["model"] for c in s1} == {"musicgen", "audioldm2"}
    assert all("model" not in c for c in listening_test.public_view(s1))     # model hidden


def test_ratings_are_saved_and_aggregated(fake_project):
    session = listening_test.build_session(samples_db.load_metadata())
    n = len(session)
    listening_test.save_ratings("listener-1", session, [4] * n, [3] * n)
    listening_test.save_ratings("listener-2", session, [2] * n, [5] * n)
    summary = listening_test.aggregate(listening_test.load_ratings()).set_index("model")
    assert summary.loc["musicgen", "listeners"] == 2
    assert summary.loc["musicgen", "ratings"] == n           # n/2 clips x 2 listeners
    assert summary.loc["audioldm2", "OVL mean"] == pytest.approx(3.0)
    assert summary.loc["audioldm2", "REL mean"] == pytest.approx(4.0)
    assert listening_test.plot_aggregate(listening_test.aggregate(listening_test.load_ratings())) is not None
    with pytest.raises(ValueError):
        listening_test.save_ratings("x", session, [6] * n, [3] * n)      # out of range
    with pytest.raises(ValueError):
        listening_test.save_ratings("  ", session, [3] * n, [3] * n)     # no name


def fake_metrics_json(entries) -> dict:
    """Run evaluate.summarize on synthetic per-clip scores and write metrics.json."""
    from scripts import evaluate

    rng = np.random.default_rng(0)
    df = pd.DataFrame([{**{k: e[k] for k in ("file", "model", "prompt_id", "genre", "indian", "seed",
                                              "duration_s", "sample_rate", "generation_time_s")},
                        "real_time_factor": e["generation_time_s"] / e["duration_s"],
                        "energy_above_8khz_pct": 0.0, "clap_score": float(rng.uniform(0.2, 0.5))}
                       for e in entries if e["model"] != "melody"])
    div = pd.DataFrame([{"model": m, "prompt_id": pid, "genre": g["genre"].iloc[0], "n_seeds": len(g),
                         "diversity": float(rng.uniform(0.1, 0.4))}
                        for (m, pid), g in df.groupby(["model", "prompt_id"])])
    per_model, by_genre = evaluate.summarize(df, div)
    metrics = {"label": "TEST DATA", "created": "test", "generated_on": ["synthetic test data"],
               "settings": {"audioldm2": {"num_inference_steps": [100]}},
               "per_model": per_model, "per_genre": by_genre.to_dict(orient="records"),
               "fad_kl": {"status": "N/A - add reference clips: test", "n_reference_clips": 0},
               "hum_to_music": {"status": "no hum-to-music samples"}}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f)
    return metrics


def test_evaluate_summary_and_measured_charts(fake_project):
    m = fake_metrics_json(fake_project)
    pm = m["per_model"]
    assert set(pm) == {"musicgen", "audioldm2"}
    assert pm["musicgen"]["n_clips"] == 10 * len(SEEDS)
    assert pm["musicgen"]["bias_check"]["n_indian"] == 2 * len(SEEDS)        # Indian classical + Bollywood
    assert len(m["per_genre"]) == 20
    for fig in (figures.measured_overview(m), figures.measured_clap_by_genre(m),
                figures.measured_bias_check(m), figures.measured_bandwidth(fake_project)):
        assert fig is not None
    figures.plt.close("all")


def test_app_tabs_work_without_models(fake_project):
    import app

    fake_metrics_json(fake_project)
    demo = app.build_demo()                         # the whole UI builds
    assert demo is not None

    header, mg_audio, mg_mel, mg_info, al_audio, al_mel, al_info = app.gallery_view("Jazz", 1)
    assert "Smooth jazz" in header and mg_audio.endswith("jazz_seed1.wav") and al_audio.endswith("jazz_seed1.wav")
    assert "AI-generated" in mg_info and "AI-generated" in al_info

    summary, genre, notes, *plots = app.measured_tables()
    assert list(summary.columns)[0] == "Metric" and len(genre) == 10 and all(p is not None for p in plots)
    assert "N/A" in summary.iloc[-1, 1]           # FAD row says N/A without reference clips

    session = listening_test.build_session(samples_db.load_metadata())
    submit = app.make_submit_handler(session)
    out = submit("viva-test", *([4] * len(session)), *([5] * len(session)))
    assert "viva-test" in out[0]
    assert listening_test.load_ratings()["listener"].eq("viva-test").sum() == len(session)
    figures.plt.close("all")


def test_compare_rejects_empty_prompt():
    import gradio as gr

    import app

    with pytest.raises(gr.Error):
        app.run_compare("  ", 5, 0, True, True)
