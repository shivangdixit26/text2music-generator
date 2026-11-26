"""
evaluate.py - compute this project's own metrics over samples/ (report Step 3).

Reads samples/metadata.json and the WAV files, then writes
    results/metrics.json        - every summary number (label: "Measured in this project")
    results/metrics.csv         - one row per clip
    results/metrics_by_genre.csv
and prints a comparison table.

Metrics
  * CLAP score per clip, per model and per genre (higher = better text match)
  * Diversity per prompt (needs >= 2 seeds), averaged per model
  * Generation time and real-time factor
  * Indian-genre bias check (report 5.1): Indian vs Western prompts
  * Share of energy above 8 kHz (report 4.4, bandwidth)
  * Hum-to-music: chroma correlation of the output with the input melody
  * FAD (CLAP embeddings) and KL (AST labels) - ONLY when data/reference/
    holds at least config.MIN_REFERENCE_CLIPS real music clips

    python scripts/evaluate.py
    python scripts/evaluate.py --no-kl       # skip the AudioSet classifier
"""

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import audio_utils, metrics, samples_db  # noqa: E402
from src import device as dev  # noqa: E402
# The CLAP / AST model modules are imported inside the functions that need them,
# so the pure summary code below can be imported (and unit-tested) without PyTorch.
from src.reported_results import MEASURED_LABEL  # noqa: E402

TEXT_MODELS = ["musicgen", "audioldm2"]
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def r(x, digits=4):
    """Round for JSON; keep NaN as None."""
    return None if x is None or x != x else round(float(x), digits)


def reference_files() -> list:
    if not config.REFERENCE_DIR.exists():
        return []
    return sorted(p for p in config.REFERENCE_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)


def evaluate_text_clips(entries: list):
    """CLAP score, time, RTF and bandwidth for every MusicGen / AudioLDM 2 clip."""
    from src import clap_embed

    rows, clips = [], []
    for e in entries:
        wave, sr = audio_utils.load_audio(samples_db.clip_path(e))
        clips.append((wave, sr))
        rows.append({
            "file": e["file"], "model": e["model"], "prompt_id": e["prompt_id"], "genre": e["genre"],
            "indian": e["indian"], "seed": e["seed"], "prompt": e["prompt"],
            "duration_s": round(len(wave) / sr, 3), "sample_rate": sr,
            "generation_time_s": e["generation_time_s"],
            "real_time_factor": round(metrics.real_time_factor(e["generation_time_s"], len(wave) / sr), 3),
            "energy_above_8khz_pct": round(100 * audio_utils.energy_fraction_above(wave, sr, 8000), 3),
        })
    print(f"Computing CLAP embeddings for {len(clips)} clips ...")
    audio_emb = clap_embed.audio_embeddings(clips)
    text_emb = clap_embed.text_embeddings([row["prompt"] for row in rows])
    scores = metrics.cosine_similarity_rows(audio_emb, text_emb)
    for row, score in zip(rows, scores):
        row["clap_score"] = round(float(score), 4)
    return pd.DataFrame(rows), audio_emb, clips


def diversity_table(df: pd.DataFrame, audio_emb: np.ndarray) -> pd.DataFrame:
    """Diversity of each (model, prompt) group of seeds."""
    out = []
    for (model, prompt_id), group in df.groupby(["model", "prompt_id"]):
        value = metrics.diversity(audio_emb[group.index.to_numpy()]) if len(group) >= 2 else np.nan
        out.append({"model": model, "prompt_id": prompt_id, "genre": group["genre"].iloc[0],
                    "n_seeds": len(group), "diversity": value})
    return pd.DataFrame(out)


def fad_and_kl(df, audio_emb, clips, use_kl: bool) -> dict:
    """FAD (CLAP embeddings) and set-level KL against data/reference/, if enough clips exist."""
    files = reference_files()
    result = {"n_reference_clips": len(files), "min_required": config.MIN_REFERENCE_CLIPS,
              "fad_embedding": "CLAP (laion/clap-htsat-unfused), 512-d",
              "kl_classifier": config.AST_MODEL_ID}
    if len(files) < config.MIN_REFERENCE_CLIPS:
        result["status"] = (f"N/A - add reference clips: found {len(files)} in data/reference/, "
                            f"need at least {config.MIN_REFERENCE_CLIPS} (see README).")
        return result

    from src import clap_embed

    print(f"Embedding {len(files)} reference clips ...")
    ref_clips = [audio_utils.load_audio(p) for p in files]
    ref_emb = clap_embed.audio_embeddings(ref_clips)
    result["status"] = "computed"
    result["per_model"] = {}
    ref_probs = None
    if use_kl:
        from src import ast_labels
        clap_embed.unload_model()
        ref_probs = ast_labels.label_distributions(ref_clips)

    for model in TEXT_MODELS:
        idx = df.index[df["model"] == model].to_numpy()
        if len(idx) < 2:
            continue
        value, notes = metrics.fad(ref_emb, audio_emb[idx], eps=config.FAD_EPS)
        entry = {"fad_clap": r(value), "n_generated": int(len(idx)), "warnings": notes}
        if use_kl:
            from src import ast_labels
            gen_probs = ast_labels.label_distributions([clips[i] for i in idx])
            entry["kl_set_level"] = r(metrics.set_kl(ref_probs, gen_probs))
        result["per_model"][model] = entry
    if use_kl:
        from src import ast_labels
        ast_labels.unload_model()
    return result


def melody_check(all_entries: list) -> dict:
    """
    Does the hum-to-music output follow the input melody?
    Chroma correlation (output vs input melody), compared with a baseline:
    the same input melody vs MusicGen text-only clips (which never heard it).
    """
    melody_entries = [e for e in all_entries if e["model"] == "melody" and e.get("input_file")]
    if not melody_entries:
        return {"status": "no hum-to-music samples"}
    hum, hum_sr = audio_utils.load_audio(config.SAMPLES_DIR / melody_entries[0]["input_file"])
    per_example = []
    for e in melody_entries:
        wave, sr = audio_utils.load_audio(samples_db.clip_path(e))
        per_example.append({"file": e["file"], "style": e["prompt"],
                            "chroma_correlation": r(audio_utils.chroma_correlation(hum, hum_sr, wave, sr)),
                            "generation_time_s": e["generation_time_s"]})
    baseline_values = []
    for e in samples_db.find(all_entries, model="musicgen"):
        wave, sr = audio_utils.load_audio(samples_db.clip_path(e))
        baseline_values.append(audio_utils.chroma_correlation(hum, hum_sr, wave, sr))
    return {
        "status": "computed",
        "metric": "mean per-frame Pearson correlation of 12-bin chroma (1 = same notes, 0 = unrelated)",
        "examples": per_example,
        "mean_chroma_correlation": r(np.mean([x["chroma_correlation"] for x in per_example])),
        "baseline_text_only_musicgen": r(np.mean(baseline_values)) if baseline_values else None,
        "baseline_n_clips": len(baseline_values),
    }


def summarize(df: pd.DataFrame, div: pd.DataFrame):
    """
    Turn the per-clip table (df) and the diversity table (div) into
    per-model numbers and a per-genre table. Pure pandas - no models needed.
    """
    per_model = {}
    for model in TEXT_MODELS:
        sub, dsub = df[df["model"] == model], div[div["model"] == model]
        if sub.empty:
            continue
        is_indian = sub["indian"].astype(bool)
        indian, western = sub[is_indian], sub[~is_indian]
        per_model[model] = {
            "name": config.MODEL_NAMES[model], "model_id": config.MODEL_IDS[model],
            "n_clips": int(len(sub)), "n_prompts": int(sub["prompt_id"].nunique()),
            "seeds": sorted(int(s) for s in sub["seed"].unique()),
            "sample_rate": int(sub["sample_rate"].iloc[0]),
            "clap_score_mean": r(sub["clap_score"].mean()), "clap_score_std": r(sub["clap_score"].std(ddof=1)),
            "diversity_mean": r(dsub["diversity"].mean()) if dsub["diversity"].notna().any() else None,
            "generation_time_mean_s": r(sub["generation_time_s"].mean(), 2),
            "generation_time_std_s": r(sub["generation_time_s"].std(ddof=1), 2),
            "real_time_factor_mean": r(sub["real_time_factor"].mean(), 3),
            "audio_duration_mean_s": r(sub["duration_s"].mean(), 2),
            "energy_above_8khz_pct_mean": r(sub["energy_above_8khz_pct"].mean(), 3),
            "bias_check": {
                "clap_indian_mean": r(indian["clap_score"].mean()), "n_indian": int(len(indian)),
                "clap_western_mean": r(western["clap_score"].mean()), "n_western": int(len(western)),
                "gap_western_minus_indian": r(western["clap_score"].mean() - indian["clap_score"].mean()),
            },
        }

    # ---- per genre ----
    genre_rows = []
    for (model, prompt_id), sub in df.groupby(["model", "prompt_id"]):
        d = div[(div["model"] == model) & (div["prompt_id"] == prompt_id)]["diversity"]
        genre_rows.append({
            "model": model, "prompt_id": int(prompt_id), "genre": sub["genre"].iloc[0],
            "indian": bool(sub["indian"].iloc[0]), "n_clips": int(len(sub)),
            "clap_score_mean": round(sub["clap_score"].mean(), 4),
            "diversity": round(float(d.iloc[0]), 4) if len(d) and d.iloc[0] == d.iloc[0] else None,
            "generation_time_mean_s": round(sub["generation_time_s"].mean(), 2),
        })
    by_genre = pd.DataFrame(genre_rows).sort_values(["prompt_id", "model"])
    return per_model, by_genre


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-kl", action="store_true", help="skip KL (AudioSet classifier)")
    args = parser.parse_args()

    all_entries = samples_db.load_metadata()
    text_entries = [e for e in all_entries if e["model"] in TEXT_MODELS]
    if not text_entries:
        sys.exit("No samples found. Run `python scripts/generate_samples.py` first.")
    dev.require_torch()
    print(f"Device: {dev.device_summary()}  |  {len(text_entries)} text-to-music clips")

    df, audio_emb, clips = evaluate_text_clips(text_entries)
    div = diversity_table(df, audio_emb)
    per_model, by_genre = summarize(df, div)

    # ---- FAD / KL and hum-to-music ----
    fad_kl = fad_and_kl(df, audio_emb, clips, use_kl=not args.no_kl)
    from src import clap_embed
    clap_embed.unload_model()
    melody = melody_check(all_entries)

    # Settings actually used (read from the metadata, not assumed).
    a_steps = sorted({e.get("num_inference_steps") for e in text_entries if e["model"] == "audioldm2"} - {None})
    devices = sorted({e.get("device_name", e.get("device")) for e in text_entries})

    import torch
    import transformers
    import diffusers

    summary = {
        "label": MEASURED_LABEL,
        "note": "Computed by scripts/evaluate.py from the clips in samples/. "
                "These are NOT MusicCaps numbers and are not comparable to Tables 1-2 of the report.",
        "created": datetime.now().isoformat(timespec="seconds"),
        "generated_on": devices,
        "evaluated_on": dev.device_summary(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "diffusers": diffusers.__version__},
        "settings": {
            "musicgen": {"top_k": config.MUSICGEN_TOP_K, "guidance_scale": config.MUSICGEN_GUIDANCE_SCALE,
                         "tokens_per_second": config.MUSICGEN_FRAME_RATE},
            "audioldm2": {"num_inference_steps": a_steps, "guidance_scale": config.AUDIOLDM2_GUIDANCE_SCALE,
                          "negative_prompt": config.AUDIOLDM2_NEGATIVE_PROMPT},
            "clap_model": config.CLAP_MODEL_ID, "clap_sample_rate": config.CLAP_SAMPLE_RATE,
            "timing": "time.perf_counter() around generate() with torch.cuda.synchronize(); model loading excluded",
        },
        "per_model": per_model,
        "per_genre": by_genre.to_dict(orient="records"),
        "fad_kl": fad_kl,
        "hum_to_music": melody,
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    df.drop(columns=["prompt"]).to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    by_genre.to_csv(config.RESULTS_DIR / "metrics_by_genre.csv", index=False)

    print_report(summary, by_genre)


def print_report(summary: dict, by_genre: pd.DataFrame) -> None:
    """Neat terminal tables."""
    pm = summary["per_model"]
    keys = [k for k in TEXT_MODELS if k in pm]

    fk = summary["fad_kl"]

    def fmt(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    def row(label, fn):
        """One table row: the label, then fn(model_key) for each model."""
        return [label] + [fn(k) for k in keys]

    rows = [
        row("Clips evaluated", lambda k: str(pm[k]["n_clips"])),
        row("Sample rate (Hz)", lambda k: str(pm[k]["sample_rate"])),
        row("CLAP score (mean +/- sd)", lambda k: f"{fmt(pm[k]['clap_score_mean'])} +/- {fmt(pm[k]['clap_score_std'])}"),
        row("Diversity (cosine distance)", lambda k: fmt(pm[k]["diversity_mean"])),
        row("Generation time / clip (s)", lambda k: fmt(pm[k]["generation_time_mean_s"], 1)),
        row("Real-time factor", lambda k: fmt(pm[k]["real_time_factor_mean"], 2)),
        row("Energy above 8 kHz (%)", lambda k: fmt(pm[k]["energy_above_8khz_pct_mean"], 2)),
        row("CLAP - Indian prompts", lambda k: fmt(pm[k]["bias_check"]["clap_indian_mean"])),
        row("CLAP - Western prompts", lambda k: fmt(pm[k]["bias_check"]["clap_western_mean"])),
    ]
    if fk.get("status") == "computed":
        rows.append(row("FAD (CLAP embeddings)", lambda k: fmt(fk["per_model"].get(k, {}).get("fad_clap"))))
        rows.append(row("KL (AST labels, set-level)", lambda k: fmt(fk["per_model"].get(k, {}).get("kl_set_level"))))
    else:
        rows.append(["FAD / KL"] + ["N/A - add reference clips"] * len(keys))
    table = pd.DataFrame(rows, columns=["Metric"] + [pm[k]["name"] for k in keys])

    print("\n" + "=" * 78)
    print(f"{MEASURED_LABEL.upper()}  (device: {', '.join(summary['generated_on'])})")
    print("=" * 78)
    print(table.to_string(index=False))
    if fk.get("status") != "computed":
        print(f"\nFAD/KL: {fk['status']}")
    else:
        for k, v in fk["per_model"].items():
            for note in v["warnings"]:
                print(f"\nWARNING ({k}): {note}")

    print("\nPer genre (CLAP score / diversity):")
    pivot = by_genre.pivot_table(index=["prompt_id", "genre"], columns="model",
                                 values=["clap_score_mean", "diversity"], aggfunc="first")
    print(pivot.round(3).to_string())

    mel = summary["hum_to_music"]
    if mel.get("status") == "computed":
        print(f"\nHum-to-music chroma correlation with the input melody: {mel['mean_chroma_correlation']:.3f} "
              f"(baseline, text-only MusicGen clips: {mel['baseline_text_only_musicgen']:.3f})")
    print(f"\nWritten: {config.RESULTS_DIR / 'metrics.json'}, metrics.csv, metrics_by_genre.csv")


if __name__ == "__main__":
    main()
