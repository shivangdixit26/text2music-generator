"""
figures.py - every chart of the project, drawn with matplotlib.

Each function RETURNS a matplotlib Figure, so the same chart can be saved as a
PNG (scripts/make_figures.py) or shown live in the Gradio app.

Author-reported charts (Figure 2) and measured charts are kept apart and
labelled in their titles: "Reported by the authors on MusicCaps" versus
"Measured in this project".
"""

import json

import librosa.display
import numpy as np
from matplotlib.patches import FancyBboxPatch

import config
from src import audio_utils, listening_test, reported_results, samples_db
from src.plot_style import INK, INK_SECONDARY, MODEL_COLORS, label_bars, plt, style_axes

DPI = 200
NAMES = {"musicgen": "MusicGen", "audioldm2": "AudioLDM 2"}


def save(fig, name: str):
    """Save a figure as a 200-dpi PNG in results/figures/ and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def load_metrics():
    """results/metrics.json as a dict, or None if evaluate.py has not been run."""
    path = config.RESULTS_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tint(hex_color: str, amount: float = 0.12) -> tuple:
    """A pale version of a colour (mix with white) for box fills."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - amount * (1 - rgb))


# ----------------------------------------------------------------------------
# Figure 1 - pipeline diagram
# ----------------------------------------------------------------------------

def figure1_pipeline():
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.set_axis_off()

    def box(x, y, w, h, text, color, bold=False, size=8.6):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                               linewidth=1.4, edgecolor=color, facecolor=tint(color))
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.35)
        return (x, y, w, h)

    def arrow(x1, y1, x2, y2, color=INK_SECONDARY):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.3,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 11})

    blue, orange, gray = MODEL_COLORS["musicgen"], MODEL_COLORS["audioldm2"], "#666666"
    green = MODEL_COLORS["melody"]

    # Input prompt
    box(0.15, 2.35, 1.6, 0.9, "Text prompt\n\"Smooth jazz with\nsaxophone solo ...\"", gray, bold=True)

    # MusicGen branch (top)
    top_y, h = 3.75, 0.95
    ax.text(2.15, top_y + h + 0.18, "Model A - MusicGen (autoregressive transformer)", color=INK,
            fontsize=10, fontweight="bold")
    b1 = box(2.15, top_y, 1.75, h, "T5 text encoder\n(frozen)", blue)
    b2 = box(4.25, top_y, 2.25, h, "Transformer decoder\npredicts tokens one step\nat a time (top-k 250, CFG 3.0)", blue)
    b3 = box(6.85, top_y, 1.95, h, "EnCodec tokens\n4 codebooks, 50 Hz\n(10 s = 500 steps)", blue)
    b4 = box(9.15, top_y, 1.6, h, "EnCodec\ndecoder", blue)

    # AudioLDM 2 branch (bottom)
    bot_y = 0.75
    ax.text(2.15, bot_y - 0.42, "Model B - AudioLDM 2 (latent diffusion)", color=INK,
            fontsize=10, fontweight="bold")
    c1 = box(2.15, bot_y, 1.75, h, "CLAP + FLAN-T5\n-> GPT-2\n\"language of audio\"", orange)
    c2 = box(4.25, bot_y, 2.25, h, "Diffusion U-Net\nnoise -> latent in 100 steps\n(CFG 3.5 + negative prompt)", orange)
    c3 = box(6.85, bot_y, 1.95, h, "VAE decoder\nlatent ->\nmel-spectrogram", orange)
    c4 = box(9.15, bot_y, 1.6, h, "HiFi-GAN\nvocoder (GAN)", orange)

    # Hum-to-music input (feeds MusicGen-Melody, a MusicGen variant)
    box(4.25, 2.3, 2.25, 0.9, "Hummed melody\n-> chromagram\n(MusicGen-Melody only)", green, size=8.2)
    arrow(5.375, 3.2, 5.375, top_y)

    # Outputs
    box(9.15, 2.55, 1.6, 0.55, "Audio out\n32 kHz  |  16 kHz", gray, size=8.0)

    # Shared evaluation
    box(11.1, 1.3, 1.75, 3.0,
        "Shared\nevaluation\n\nCLAP score\nDiversity\nFAD, KL\nGeneration time\n\nBlind test\nOVL / REL",
        gray, bold=False, size=8.6)

    # Arrows - prompt into both branches
    arrow(1.75, 2.95, 2.15, top_y + h / 2)
    arrow(1.75, 2.65, 2.15, bot_y + h / 2)
    for (xa, ya, wa, ha), (xb, _, _, _) in [(b1, b2), (b2, b3), (b3, b4), (c1, c2), (c2, c3), (c3, c4)]:
        arrow(xa + wa, ya + ha / 2, xb, ya + ha / 2)
    # branch outputs -> audio box -> evaluation
    arrow(9.95, top_y, 9.95, 3.1)
    arrow(9.95, bot_y + h, 9.95, 2.55)
    arrow(10.75, 2.82, 11.1, 2.82)

    ax.set_title("Figure 1: System pipeline - the same prompt goes to an autoregressive transformer (top)\n"
                 "and a latent diffusion model (bottom); both outputs are evaluated with the same metrics",
                 fontsize=11, color=INK, loc="left")
    return fig


# ----------------------------------------------------------------------------
# Figure 2 - author-reported FAD and human ratings (Table 2)
# ----------------------------------------------------------------------------

def figure2_reported():
    values = reported_results.figure2_values()
    keys = ["musicgen", "audioldm2"]
    labels = ["MusicGen-Medium\n(re-run by [2])", "AudioLDM 2-Full"]
    colors = [MODEL_COLORS[k] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})

    bars = ax1.bar([0, 1], [values[k]["FAD"] for k in keys], width=0.36, color=colors)
    label_bars(ax1, bars, "{:.2f}")
    ax1.set_xticks([0, 1], labels)
    ax1.set_ylabel("FAD")
    ax1.set_ylim(0, 6)
    ax1.set_title("FAD (lower is better)")
    style_axes(ax1, "y")

    x = np.arange(2)
    width = 0.26
    for i, k in enumerate(keys):
        b = ax2.bar(x + (i - 0.5) * (width + 0.03), [values[k]["OVL"], values[k]["REL"]], width,
                    color=colors[i], label=labels[i].replace("\n", " "))
        label_bars(ax2, b, "{:.2f}")
    ax2.set_xticks(x, ["OVL (overall quality)", "REL (relevance)"])
    ax2.set_ylim(0, 5)
    ax2.set_ylabel("Human rating (1-5)")
    ax2.set_title("Human ratings (higher is better)")
    ax2.legend(loc="upper left", ncols=2)
    style_axes(ax2, "y")

    fig.suptitle(f"Figure 2: {reported_results.REPORTED_LABEL} - {reported_results.TABLE2_SOURCE}, "
                 "common 16 kHz setup (not measured in this project)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Measured charts (from results/metrics.json)
# ----------------------------------------------------------------------------

def measured_overview(m: dict):
    pm = m["per_model"]
    keys = [k for k in ("musicgen", "audioldm2") if k in pm]
    colors = [MODEL_COLORS[k] for k in keys]
    labels = [NAMES[k] for k in keys]
    x = np.arange(len(keys))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    # CLAP score
    vals = [pm[k]["clap_score_mean"] for k in keys]
    errs = [pm[k]["clap_score_std"] or 0 for k in keys]
    b = axes[0].bar(x, vals, 0.45, yerr=errs, capsize=3, color=colors,
                    error_kw={"elinewidth": 1, "ecolor": INK_SECONDARY})
    label_bars(axes[0], b, "{:.3f}", errors=errs)
    axes[0].set_title("CLAP score (higher = better match)")
    axes[0].set_ylabel("Cosine similarity")
    # Diversity
    vals = [pm[k]["diversity_mean"] if pm[k]["diversity_mean"] is not None else np.nan for k in keys]
    b = axes[1].bar(x, vals, 0.45, color=colors)
    label_bars(axes[1], b, "{:.3f}")
    axes[1].set_title("Diversity across seeds")
    axes[1].set_ylabel("Mean cosine distance")
    if all(v != v for v in vals):
        axes[1].text(0.5, 0.5, "needs >= 2 seeds", transform=axes[1].transAxes, ha="center",
                     color=INK_SECONDARY)
    # Generation time
    vals = [pm[k]["generation_time_mean_s"] for k in keys]
    errs = [pm[k]["generation_time_std_s"] or 0 for k in keys]
    b = axes[2].bar(x, vals, 0.45, yerr=errs, capsize=3, color=colors,
                    error_kw={"elinewidth": 1, "ecolor": INK_SECONDARY})
    label_bars(axes[2], b, "{:.1f} s", errors=errs)
    axes[2].set_title(f"Generation time per {pm[keys[0]]['audio_duration_mean_s']:.0f}-s clip")
    axes[2].set_ylabel("Seconds (model loading excluded)")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.margins(y=0.18)
        style_axes(ax, "y")
    n = pm[keys[0]]["n_clips"]
    fig.suptitle(f"{reported_results.MEASURED_LABEL} - {n} clips per model, {', '.join(m['generated_on'])}",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def measured_clap_by_genre(m: dict):
    rows = m["per_genre"]
    genres = []
    for row in sorted(rows, key=lambda r: r["prompt_id"]):
        label = row["genre"] + ("  (Indian)" if row["indian"] else "")
        if label not in genres:
            genres.append(label)
    y = np.arange(len(genres))
    height = 0.36
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for i, k in enumerate(("musicgen", "audioldm2")):
        by_label = {r["genre"] + ("  (Indian)" if r["indian"] else ""): r["clap_score_mean"]
                    for r in rows if r["model"] == k}
        vals = [by_label.get(g, np.nan) for g in genres]
        bars = ax.barh(y + (i - 0.5) * (height + 0.04), vals, height, color=MODEL_COLORS[k], label=NAMES[k])
        for bar, v in zip(bars, vals):
            if v == v:
                ax.annotate(f"{v:.2f}", (max(v, 0), bar.get_y() + bar.get_height() / 2), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, genres)
    ax.invert_yaxis()
    ax.axvline(0, color="#c2c2c2", linewidth=0.8)
    ax.set_xlabel("CLAP score (mean over seeds)")
    ax.set_title(f"CLAP score per genre - {reported_results.MEASURED_LABEL}", loc="left")
    ax.legend(loc="lower right")
    ax.margins(x=0.12)
    style_axes(ax, "x")
    fig.tight_layout()
    return fig


def measured_bias_check(m: dict):
    pm = m["per_model"]
    keys = [k for k in ("musicgen", "audioldm2") if k in pm]
    x = np.arange(2)
    width = 0.32
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for i, k in enumerate(keys):
        bc = pm[k]["bias_check"]
        bars = ax.bar(x + (i - 0.5) * (width + 0.03), [bc["clap_western_mean"], bc["clap_indian_mean"]],
                      width, color=MODEL_COLORS[k], label=NAMES[k])
        label_bars(ax, bars, "{:.3f}")
    bc0 = pm[keys[0]]["bias_check"]
    ax.set_xticks(x, [f"Western prompts (n={bc0['n_western']})", f"Indian prompts (n={bc0['n_indian']})"])
    ax.set_ylabel("CLAP score")
    ax.margins(y=0.2)
    ax.set_title(f"Genre-bias check (report 5.1) - {reported_results.MEASURED_LABEL}", loc="left")
    ax.legend(loc="upper right", ncols=2)
    style_axes(ax, "y")
    fig.tight_layout()
    return fig


def measured_bandwidth(entries: list):
    """Average spectrum over ALL clips of each model (concatenated)."""
    clips = {}
    for k in ("musicgen", "audioldm2"):
        waves, sr = [], None
        for e in samples_db.find(entries, model=k):
            w, sr = audio_utils.load_audio(samples_db.clip_path(e))
            waves.append(w)
        if waves:
            clips[k] = (np.concatenate(waves), sr, f"{NAMES[k]} ({len(waves)} clips)")
    if not clips:
        return None
    fig = audio_utils.plot_spectrum_comparison(
        clips, title=f"Audio bandwidth (report 4.4) - {reported_results.MEASURED_LABEL}")
    return fig


def measured_hum_chroma(entries: list):
    mel = [e for e in entries if e["model"] == "melody" and e.get("input_file")]
    if not mel:
        return None
    e = mel[0]
    hum, hum_sr = audio_utils.load_audio(config.SAMPLES_DIR / e["input_file"])
    out, out_sr = audio_utils.load_audio(samples_db.clip_path(e))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    for ax, (wave, sr, title) in zip(axes, [(hum, hum_sr, "Input: hummed melody (synthetic test tune)"),
                                            (out, out_sr, f"Output: \"{e['prompt']}\"")]):
        chroma = audio_utils.compute_chroma(wave, sr)
        librosa.display.specshow(chroma, sr=22050, hop_length=1024, x_axis="time", y_axis="chroma",
                                 ax=ax, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time (s)")
    corr = audio_utils.chroma_correlation(hum, hum_sr, out, out_sr)
    fig.suptitle(f"Hum-to-music with MusicGen-Melody - chroma correlation {corr:.2f} "
                 f"({reported_results.MEASURED_LABEL})", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def measured_listening_test():
    """Blind-test chart, or None while results/ratings.csv has no ratings."""
    ratings = listening_test.load_ratings()
    if ratings.empty:
        return None
    return listening_test.plot_aggregate(listening_test.aggregate(ratings))
