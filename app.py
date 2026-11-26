"""
app.py - Gradio web demo (report Step 6).

    python app.py            # local:  http://127.0.0.1:7860
    python app.py --share    # also creates a public gradio.live link
    python app.py --fast     # fast mode for CPU / small GPUs (5-s clips, 25 diffusion steps)

Tabs
  1. Text-to-Music (Compare)  MusicGen and AudioLDM 2 side by side
  2. Hum-to-Music             melody + style -> arrangement (MusicGen-Melody)
  3. Sample Gallery           pre-generated clips, plays instantly (no GPU)
  4. Blind Listening Test     OVL / REL ratings, model hidden until submit
  5. Results                  author-reported tables vs measured-in-this-project metrics
  6. How it works             pipeline, architectures, bandwidth, ethics

Models are only loaded when you press Generate, so the app opens (and the
Gallery, Results and How-it-works tabs work) even on a machine that cannot
run the models.
"""

import argparse
import inspect
import traceback
from datetime import datetime

import gradio as gr
import pandas as pd

import config
import prompts
from src import audio_utils, figures, listening_test, reported_results, samples_db
from src import device as dev
from src.plot_style import plt

GRADIO_MAJOR = int(gr.__version__.split(".")[0])
AI_LABEL = "🤖 AI-generated audio"
GENRES = [p["genre"] for p in prompts.PROMPTS]
REPORTED = reported_results.REPORTED_LABEL
MEASURED = reported_results.MEASURED_LABEL

# ============================================================================
# Small helpers
# ============================================================================


def audio_player(label: str, value=None, **kwargs) -> gr.Audio:
    """An audio player with a download button (the option's name differs between Gradio versions)."""
    params = inspect.signature(gr.Audio.__init__).parameters
    options = {"label": label, "type": "filepath", "interactive": False, "value": value}
    if "buttons" in params:
        options["buttons"] = ["download"]
    elif "show_download_button" in params:
        options["show_download_button"] = True
    options.update(kwargs)
    return gr.Audio(**options)


def show(fig):
    """Hand a matplotlib figure to Gradio and release pyplot's reference to it."""
    if fig is not None:
        plt.close(fig)
    return fig


def friendly_error(error: BaseException) -> str:
    """Turn an exception into a short message for the audience."""
    traceback.print_exc()
    if not dev.torch_available():
        return ("⚠️ **Live generation is not available on this machine** - PyTorch could not be loaded "
                f"(`{dev.TORCH_ERROR[:140]}`). Run the Colab notebook and use its public Gradio link for live "
                "generation. The Gallery, Results and How-it-works tabs work here.")
    if dev.is_out_of_memory(error):
        dev.unload_all_models()
        return ("⚠️ **Out of memory.** The models were unloaded. Try a shorter duration, "
                "or restart in fast mode: `python app.py --fast`.")
    text = str(error)
    if isinstance(error, OSError) and ("cached" in text or "Can't load" in text or "offline" in text.lower()):
        return ("⚠️ **This model's weights are not downloaded yet** (and there is no internet connection to fetch "
                "them now). Run `python scripts/download_models.py` once while online, then try again.")
    return f"⚠️ **Generation failed:** `{type(error).__name__}: {str(error)[:300]}`"


def new_output_path(model_key: str, seed: int):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return config.OUTPUTS_DIR / f"{stamp}_{model_key}_seed{seed}_AI-generated.wav"


def info_table(model_key: str, wave, sr: int, seconds: float, clap: str, extra: list = ()) -> str:
    """Markdown card under each output: the AI label plus the numbers for this clip."""
    length = len(wave) / sr
    rows = [
        ("Generation time", f"{seconds:.1f} s (model loading excluded)"),
        ("Audio length", f"{length:.1f} s"),
        ("Real-time factor", f"{seconds / length:.2f} s of compute per s of audio"),
        ("Sample rate", f"{sr:,} Hz (frequencies up to {sr // 2000} kHz)"),
        ("CLAP score (this clip)", clap),
        *extra,
        ("Device", dev.device_summary()),
    ]
    body = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return (f"<span class='ai-badge'>{AI_LABEL}</span> **{config.MODEL_NAMES[model_key]}** "
            f"(`{config.MODEL_IDS[model_key]}`)\n\n| This clip | Value |\n|---|---|\n{body}")


def clap_text(wave, sr, prompt: str) -> str:
    """CLAP score of one clip as text (never fails the whole generation)."""
    try:
        from src import clap_embed
        return f"{clap_embed.clap_score(wave, sr, prompt):.3f}"
    except Exception as error:  # pragma: no cover - shown in the UI instead
        traceback.print_exc()
        return f"n/a ({type(error).__name__})"


def status_text() -> str:
    loaded = ", ".join(config.MODEL_NAMES.get(m, m.upper()) for m in dev.loaded_models()) or "none"
    used = (f" · **GPU memory in use:** {dev.gpu_used_gb():.1f} GB"
            if dev.torch_available() and dev.get_device() in ("cuda", "mps") else "")
    return f"**Device:** {dev.device_summary()} · **Loaded models:** {loaded}{used}"


def free_gpu():
    dev.unload_all_models()
    return status_text() + " · ✅ memory freed"


# ============================================================================
# Tab 1 - Text-to-Music (Compare)
# ============================================================================


def _generate_text(model_key: str, prompt: str, duration: float, seed: int, progress):
    """Run one text-to-music model with progress messages."""
    if model_key == "musicgen":
        from src import musicgen_gen as module
        if not module.is_loaded():
            progress(0.02, desc="MusicGen: loading model ...")
            module.load_model()
        tokens = module.tokens_for(duration)
        progress(0.1, desc=f"MusicGen: predicting {tokens} audio-token steps, left to right ...")
        return module.generate(prompt, duration, seed)

    from src import audioldm2_gen as module
    if not module.is_loaded():
        progress(0.02, desc="AudioLDM 2: loading pipeline ...")
        module.load_model()

    def on_step(step, total):
        progress(step / total, desc=f"AudioLDM 2: denoising step {step}/{total}")

    return module.generate(prompt, duration, seed, step_callback=on_step)


def run_compare(prompt, duration, seed, use_musicgen, use_audioldm2, progress=gr.Progress()):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please type a prompt or click one of the example prompts.")
    if not (use_musicgen or use_audioldm2):
        raise gr.Error("Tick at least one model.")
    duration = config.clamp_duration(float(duration))
    seed = int(seed)

    outputs, waves = {}, {}
    for key, enabled in (("musicgen", use_musicgen), ("audioldm2", use_audioldm2)):
        if not enabled:
            outputs[key] = [None, None, "*Not selected.*", gr.update(value=None, visible=False)]
            continue
        try:
            wave, sr, seconds = _generate_text(key, prompt, duration, seed, progress)
            path = audio_utils.save_wav(new_output_path(key, seed), wave, sr,
                                        comment=f"AI-generated by {config.MODEL_IDS[key]} | prompt: {prompt}")
            progress(0.98, desc="Scoring with CLAP ...")
            extra = [("Denoising steps", str(config.audioldm2_steps()))] if key == "audioldm2" else \
                    [("Audio tokens", f"{int(duration * config.MUSICGEN_FRAME_RATE)} steps x 4 codebooks")]
            info = info_table(key, wave, sr, seconds, clap_text(wave, sr, prompt), extra)
            mel = show(audio_utils.plot_mel_spectrogram(wave, sr, config.MODEL_NAMES[key]))
            outputs[key] = [str(path), mel, info, gr.update(value=str(path), visible=True)]
            waves[key] = (wave, sr, config.MODEL_NAMES[key])
        except Exception as error:
            outputs[key] = [None, None, friendly_error(error), gr.update(value=None, visible=False)]

    spectrum = show(audio_utils.plot_spectrum_comparison(waves)) if waves else None
    return [*outputs["musicgen"], *outputs["audioldm2"], spectrum, status_text()]


# ============================================================================
# Tab 2 - Hum-to-Music
# ============================================================================


def test_melody_path() -> str:
    """Path of the synthetic test melody (created on first use)."""
    path = config.SAMPLES_DIR / "melody" / "test_melody.wav"
    if not path.exists():
        path = config.OUTPUTS_DIR / "test_melody.wav"
        audio_utils.save_wav(path, audio_utils.make_test_melody(32000), 32000)
    return str(path)


def run_hum(audio_path, style, duration, seed, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Record or upload a melody first (or click 'Use the test melody').")
    style = (style or "").strip() or prompts.HUM_STYLE_EXAMPLES[0]
    duration = config.clamp_duration(float(duration))
    seed = int(seed)
    try:
        from src import melody_gen
    except Exception as error:      # PyTorch missing / blocked
        raise gr.Error(friendly_error(error).replace("*", "").replace("`", ""))

    try:
        hum, hum_sr = audio_utils.load_audio(audio_path)
        prepared, prepared_sr = melody_gen.prepared_melody_for_display(hum, hum_sr, duration)
    except ValueError as error:
        raise gr.Error(str(error))
    input_fig = show(audio_utils.plot_chromagram(prepared, prepared_sr,
                                                 f"Input melody ({len(prepared) / prepared_sr:.1f} s, cleaned)"))
    try:
        if not melody_gen.is_loaded():
            progress(0.02, desc="MusicGen-Melody: loading model (1.5B parameters) ...")
            melody_gen.load_model()
        progress(0.1, desc="MusicGen-Melody: extracting the chromagram and generating ...")
        wave, sr, seconds = melody_gen.generate(hum, hum_sr, style, duration, seed)
    except Exception as error:
        return None, input_fig, None, friendly_error(error), gr.update(visible=False), status_text()

    path = audio_utils.save_wav(new_output_path("melody", seed), wave, sr,
                                comment=f"AI-generated by {config.MELODY_MODEL_ID} | style: {style}")
    output_fig = show(audio_utils.plot_chromagram(wave, sr, "Output arrangement"))
    corr = audio_utils.chroma_correlation(prepared, prepared_sr, wave, sr)
    info = info_table("melody", wave, sr, seconds, clap_text(wave, sr, style),
                      [("Chroma correlation with the input", f"{corr:.2f} (1 = same notes, 0 = unrelated)")])
    return str(path), input_fig, output_fig, info, gr.update(value=str(path), visible=True), status_text()


# ============================================================================
# Tab 3 - Sample Gallery
# ============================================================================


def _clap_scores_from_results() -> dict:
    """file -> measured CLAP score, from results/metrics.csv (if evaluate.py has run)."""
    path = config.RESULTS_DIR / "metrics.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["file"], df["clap_score"]))


def available_seeds() -> list:
    seeds = sorted({e["seed"] for e in samples_db.load_metadata() if e["model"] in ("musicgen", "audioldm2")})
    return seeds or [0]


def gallery_view(genre, seed):
    entries = samples_db.load_metadata()
    p = next(p for p in prompts.PROMPTS if p["genre"] == genre)
    scores = _clap_scores_from_results()
    header = f"### {p['genre']}{'  🇮🇳' if p['indian'] else ''}\n> *\"{p['prompt']}\"*"
    outs = []
    for key in ("musicgen", "audioldm2"):
        found = samples_db.find(entries, model=key, prompt_id=p["id"], seed=int(seed))
        if not found:
            outs += [None, None, "*No clip yet - run `python scripts/generate_samples.py`.*"]
            continue
        e = found[0]
        path = samples_db.clip_path(e)
        wave, sr = audio_utils.load_audio(path)
        clap = f"{scores[e['file']]:.3f}" if e["file"] in scores else "run evaluate.py"
        steps = (f" · {e['num_inference_steps']} denoising steps"
                 if key == "audioldm2" and e.get("num_inference_steps") else "")
        info = (f"<span class='ai-badge'>{AI_LABEL}</span> **{config.MODEL_NAMES[key]}** · seed {e['seed']}\n\n"
                f"Generated in **{e['generation_time_s']:.1f} s** on {e.get('device_name', e['device'])}{steps} · "
                f"{sr:,} Hz · {e['duration_s']:.1f} s · CLAP score **{clap}** *({MEASURED.lower()})*")
        outs += [str(path), show(audio_utils.plot_mel_spectrogram(wave, sr, config.MODEL_NAMES[key])), info]
    return [header, *outs]


# ============================================================================
# Tab 4 - Blind listening test
# ============================================================================


def listening_results():
    summary = listening_test.aggregate(listening_test.load_ratings())
    table = summary.drop(columns=["model"])
    return show(listening_test.plot_aggregate(summary)), table


def make_submit_handler(session: list):
    def submit(listener, *values):
        n = len(session)
        ovl, rel = list(values[:n]), list(values[n:])
        missing = [session[i]["clip_id"] for i in range(n) if ovl[i] is None or rel[i] is None]
        if missing:
            raise gr.Error(f"Please rate every clip (missing: {', '.join(missing)}).")
        try:
            count = listening_test.save_ratings(listener, session, [int(v) for v in ovl], [int(v) for v in rel])
        except ValueError as error:
            raise gr.Error(str(error))
        plot, table = listening_results()
        message = (f"✅ Thank you **{listener.strip()}** - {count} ratings saved to "
                   f"`{config.RATINGS_CSV.name}`. Here is which model made each clip:")
        resets = [gr.update(value=None)] * (2 * n)
        return [message, gr.update(value=listening_test.reveal(session), visible=True), plot, table,
                gr.update(value="")] + resets
    return submit


# ============================================================================
# Tab 5 - Results
# ============================================================================


def measured_tables():
    """Measured metrics -> (summary table, per-genre table, notes markdown, 3 figures)."""
    m = figures.load_metrics()
    if m is None:
        note = "No measured results yet. Run `python scripts/generate_samples.py` then `python scripts/evaluate.py`."
        empty = pd.DataFrame({"Status": ["No measured results yet"]})
        return empty, empty, note, None, None, None
    pm = m["per_model"]
    keys = [k for k in ("musicgen", "audioldm2") if k in pm]

    def fmt(v, d=3):
        return "-" if v is None else f"{v:.{d}f}"

    fk = m["fad_kl"]
    computed = fk.get("status") == "computed"
    rows = [
        ("Clips evaluated", [str(pm[k]["n_clips"]) for k in keys]),
        ("CLAP score ↑ (mean ± sd)", [f"{fmt(pm[k]['clap_score_mean'])} ± {fmt(pm[k]['clap_score_std'])}" for k in keys]),
        ("Diversity (cosine distance)", [fmt(pm[k]["diversity_mean"]) for k in keys]),
        ("Generation time per clip (s)", [fmt(pm[k]["generation_time_mean_s"], 1) for k in keys]),
        ("Real-time factor", [fmt(pm[k]["real_time_factor_mean"], 2) for k in keys]),
        ("Sample rate (Hz)", [str(pm[k]["sample_rate"]) for k in keys]),
        ("Energy above 8 kHz (%)", [fmt(pm[k]["energy_above_8khz_pct_mean"], 2) for k in keys]),
        ("CLAP - Western prompts", [fmt(pm[k]["bias_check"]["clap_western_mean"]) for k in keys]),
        ("CLAP - Indian prompts", [fmt(pm[k]["bias_check"]["clap_indian_mean"]) for k in keys]),
        ("FAD (CLAP embeddings) ↓", [fmt(fk["per_model"].get(k, {}).get("fad_clap")) if computed
                                    else "N/A – add reference clips" for k in keys]),
        ("KL (AST labels, set-level) ↓", [fmt(fk["per_model"].get(k, {}).get("kl_set_level")) if computed
                                         else "N/A – add reference clips" for k in keys]),
    ]
    summary = pd.DataFrame([[name, *vals] for name, vals in rows],
                           columns=["Metric"] + [pm[k]["name"] for k in keys])

    genre = pd.DataFrame(m["per_genre"])
    genre = genre.pivot_table(index=["prompt_id", "genre"], columns="model",
                              values=["clap_score_mean", "diversity"], aggfunc="first")
    genre.columns = [f"{'CLAP' if a == 'clap_score_mean' else 'Diversity'} - {config.MODEL_NAMES[b]}"
                     for a, b in genre.columns]
    genre = genre.reset_index().drop(columns=["prompt_id"]).round(3)

    notes = [f"**Generated on:** {', '.join(m['generated_on'])} · **evaluated:** {m['created']} · "
             f"AudioLDM 2 steps: {m['settings']['audioldm2']['num_inference_steps']}"]
    if computed:
        for k, v in fk["per_model"].items():
            notes += [f"⚠️ {config.MODEL_NAMES[k]}: {w}" for w in v["warnings"][:1]]
        notes.append(f"FAD/KL reference set: {fk['n_reference_clips']} clips in `data/reference/`.")
    else:
        notes.append(f"**FAD / KL:** {fk['status']}")
    mel = m.get("hum_to_music", {})
    if mel.get("status") == "computed":
        notes.append(f"**Hum-to-music:** chroma correlation of the output with the input melody = "
                     f"**{mel['mean_chroma_correlation']:.2f}**, versus **{mel['baseline_text_only_musicgen']:.2f}** "
                     f"for MusicGen clips that never heard the melody (baseline).")
    return (summary, genre, "\n\n".join(notes), show(figures.measured_overview(m)),
            show(figures.measured_clap_by_genre(m)), show(figures.measured_bias_check(m)))


# ============================================================================
# Text blocks for the How-it-works tab (from the report)
# ============================================================================

MUSICGEN_TEXT = """
#### Model A - MusicGen (autoregressive transformer)
1. **EnCodec** (a neural audio codec) compresses 32 kHz audio into **4 parallel streams of discrete
   tokens at 50 frames per second** (residual vector quantisation). 10 s of audio = 500 time steps
   instead of 320,000 samples.
2. A frozen **T5 text encoder** encodes the prompt.
3. A **transformer decoder** predicts the tokens one step at a time, attending to the text through
   cross-attention. A "delay" pattern lets one transformer predict all 4 codebooks:
   p(x₁…x_T | c) = Π p(x_t | x₁…x_{t-1}, c).
4. Sampling: **top-k = 250**, **classifier-free guidance 3.0**.
5. The **EnCodec decoder** turns the tokens back into a waveform.
*MusicGen-Melody* also conditions on the **chromagram** of a reference melody (hum-to-music).
"""

AUDIOLDM2_TEXT = """
#### Model B - AudioLDM 2 (latent diffusion)
1. The prompt is encoded by **CLAP** and **FLAN-T5**; a **GPT-2** model translates them into a
   "language of audio" (LOA) sequence of AudioMAE-style features.
2. A **diffusion U-Net** starts from pure Gaussian noise in a **VAE latent space** and removes noise
   step by step (**100 steps**), conditioned on the LOA through cross-attention.
   Forward process q(z_t | z₀) = N(√ᾱ_t z₀, (1-ᾱ_t) I); loss L = E‖ε - ε_θ(z_t, t, c)‖².
3. **Classifier-free guidance 3.5** + negative prompt *"low quality, noise, distorted"*.
4. The **VAE decoder** turns the latent into a mel-spectrogram, and the **HiFi-GAN vocoder** (a GAN)
   turns it into a **16 kHz** waveform.
One system combines a **VAE**, a **diffusion model**, a **GAN** and a **GPT-style transformer**.
"""

BANDWIDTH_TEXT = """
#### Sample rate and audio bandwidth (report 4.4)
MusicGen generates **32 kHz** audio, so (Nyquist) it can contain frequencies up to **16 kHz**.
AudioLDM 2 generates **16 kHz** audio, limited to **8 kHz**. The 8-16 kHz band carries cymbals,
hi-hats, breath and the "air" of a recording, so MusicGen can sound brighter, AudioLDM 2 slightly
muffled. Table 2 hides this because all clips were resampled to 16 kHz before evaluation.
The plot below is computed from this project's own samples.
"""

ETHICS_TEXT = """
#### Ethical and societal considerations (report 5.1)
- **Copyright and ownership:** models learn from existing music. If a generated clip closely resembles a
  copyrighted song, it is unclear who owns it and whether it infringes. MusicGen was trained on licensed
  music, but not every music model is, and the law is still being decided in many countries.
- **Impact on musicians:** cheap background music could reduce income for session musicians and composers;
  the same tools can also help musicians sketch ideas quickly (as hum-to-music shows).
- **Bias in training data:** public music data is dominated by Western popular music. Indian classical and
  Bollywood prompts are included to probe this - see the bias check in the Results tab.
- **Misuse and deepfakes:** audio models can imitate artists or voices. Every output in this demo is labelled
  **AI-generated** (on screen, in the file name and in the WAV metadata); watermarking such as Meta's
  *AudioSeal* can help detect generated audio.

#### Limitations and future scope (report 5.2)
- Published head-to-head results use MusicGen-Medium and AudioLDM 2-Full; this demo uses the lighter
  musicgen-small and audioldm2-music checkpoints.
- Clips are short (≤ 20 s) and mono; longer pieces need sliding-window generation.
- Benchmark scores average over genres and hide how under-represented styles are handled.
- Future work: LoRA fine-tuning of MusicGen on Indian classical music, stereo generation, and comparison with
  newer open models such as Stable Audio Open.
"""

CSS = """
#header {background: linear-gradient(120deg, #0e3d7e 0%, #2370cd 55%, #6aabf1 100%);
         border-radius: 14px; padding: 20px 26px; color: #ffffff;}
#header h1 {color: #ffffff; margin: 0 0 4px 0; font-size: 1.65em;}
#header p {color: #e8f1fd; margin: 2px 0;}
#header b, #header strong {color: #ffffff;}
#header .who {font-size: 0.95em; opacity: 0.95;}
.model-a {border-top: 4px solid #257de0 !important; border-radius: 10px !important;}
.model-b {border-top: 4px solid #f47230 !important; border-radius: 10px !important;}
.model-c {border-top: 4px solid #00b894 !important; border-radius: 10px !important;}
.ai-badge {display: inline-block; background: #191919; color: #ffffff; border-radius: 999px;
           padding: 1px 10px; font-size: 0.82em; margin-right: 6px;}
.label-reported {background: #f4f4f5; border-left: 4px solid #9c9c9c; padding: 8px 12px; border-radius: 6px;}
.label-measured {background: #eef6ff; border-left: 4px solid #257de0; padding: 8px 12px; border-radius: 6px;}
.fast-banner {background: #fff6e0; border: 1px solid #f2a600; color: #5c3d00; padding: 8px 14px; border-radius: 8px;}
footer {visibility: hidden;}
"""

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="orange", neutral_hue="slate",
                       font=["Segoe UI", "system-ui", "-apple-system", "sans-serif"])

# ============================================================================
# The interface
# ============================================================================


def build_demo() -> gr.Blocks:
    blocks_kwargs = {"title": "Text-to-Music: MusicGen vs AudioLDM 2"}
    if GRADIO_MAJOR < 6:                      # Gradio 6 takes theme/css in launch() instead
        blocks_kwargs.update(theme=THEME, css=CSS)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML("""
        <div id="header">
          <h1>🎶 Text-to-Music Generation using Generative AI</h1>
          <p><b>Transformer (MusicGen) vs Diffusion (AudioLDM 2)</b> - type a description, hum a tune,
             and compare how two families of generative models turn it into music.</p>
          <p class="who">Rakhi Tiwari · EN23CS301834 · B.Tech CSE, Sem VII · Gen AI (CS3ED13)</p>
        </div>""")
        if config.FAST_MODE:
            gr.HTML(f"<div class='fast-banner'>⚡ <b>Fast mode is ON</b> - clips are at most "
                    f"{config.FAST_MAX_DURATION_S} s and AudioLDM 2 uses {config.FAST_AUDIOLDM2_STEPS} "
                    f"denoising steps instead of {config.AUDIOLDM2_NUM_INFERENCE_STEPS}. "
                    f"Quality and timings differ from the report's settings.</div>")
        if not dev.torch_available():
            gr.HTML("<div class='fast-banner'>ℹ️ <b>Offline mode</b> - PyTorch cannot run on this machine, so live "
                    "generation is disabled here. The <b>Sample Gallery</b>, <b>Blind Listening Test</b>, "
                    "<b>Results</b> and <b>How it works</b> tabs work fully; for live generation use the public "
                    "link printed by the Colab notebook.</div>")
        with gr.Row(equal_height=True):
            status = gr.Markdown(status_text())
            free_btn = gr.Button("🧹 Free GPU memory", size="sm", scale=0, min_width=180)
        free_btn.click(free_gpu, outputs=status)

        max_duration = config.FAST_MAX_DURATION_S if config.FAST_MODE else config.DURATION_MAX_S
        default_duration = min(config.DURATION_DEFAULT_S, max_duration)

        # ------------------------------------------------------------------ Tab 1
        with gr.Tab("🎵 Text-to-Music (Compare)"):
            with gr.Row():
                with gr.Column(scale=3):
                    prompt_box = gr.Textbox(label="Text prompt", lines=2,
                                            value=prompts.PROMPTS[5]["prompt"],
                                            placeholder="Describe the music: genre, instruments, mood, tempo ...")
                    gr.Examples([[p["prompt"]] for p in prompts.PROMPTS], inputs=[prompt_box],
                                label="The 10 prompts from the report (click one)")
                with gr.Column(scale=2):
                    duration = gr.Slider(config.DURATION_MIN_S if not config.FAST_MODE else 1, max_duration,
                                         value=default_duration, step=1, label="Duration (seconds)")
                    seed = gr.Number(value=0, precision=0, label="Seed (same seed = same result)")
                    with gr.Row():
                        use_mg = gr.Checkbox(value=True, label="MusicGen")
                        use_al = gr.Checkbox(value=True, label="AudioLDM 2")
                    go = gr.Button("🎼 Generate music", variant="primary", size="lg")
                    gr.Markdown(f"MusicGen: top-k {config.MUSICGEN_TOP_K}, guidance {config.MUSICGEN_GUIDANCE_SCALE} · "
                                f"AudioLDM 2: {config.audioldm2_steps()} steps, guidance "
                                f"{config.AUDIOLDM2_GUIDANCE_SCALE}, negative prompt *\"{config.AUDIOLDM2_NEGATIVE_PROMPT}\"*")
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="model-a"):
                    gr.Markdown("### Model A - MusicGen *(autoregressive transformer, 32 kHz)*")
                    mg_audio = audio_player("MusicGen output")
                    mg_mel = gr.Plot(label="Mel-spectrogram")
                    mg_info = gr.Markdown()
                    mg_dl = gr.DownloadButton("⬇️ Download MusicGen WAV", visible=False)
                with gr.Column(elem_classes="model-b"):
                    gr.Markdown("### Model B - AudioLDM 2 *(latent diffusion, 16 kHz)*")
                    al_audio = audio_player("AudioLDM 2 output")
                    al_mel = gr.Plot(label="Mel-spectrogram")
                    al_info = gr.Markdown()
                    al_dl = gr.DownloadButton("⬇️ Download AudioLDM 2 WAV", visible=False)
            with gr.Accordion("Spectrum comparison: what lies above 8 kHz? (report 4.4)", open=True):
                spectrum = gr.Plot(label="Average spectrum of the two clips")
            go.click(run_compare, inputs=[prompt_box, duration, seed, use_mg, use_al],
                     outputs=[mg_audio, mg_mel, mg_info, mg_dl, al_audio, al_mel, al_info, al_dl, spectrum, status])

        # ------------------------------------------------------------------ Tab 2
        with gr.Tab("🎤 Hum-to-Music"):
            gr.Markdown("Hum or whistle a short tune (5-15 s), or upload a recording. **MusicGen-Melody** extracts "
                        "its **chromagram** (which of the 12 notes sound when) and writes a full arrangement that "
                        "follows the melody, in the style you describe.")
            with gr.Row():
                with gr.Column(scale=3):
                    hum_in = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                      label="Your melody (record or upload)")
                    test_btn = gr.Button("🎹 Use the test melody (synthetic 'Ode to Joy', public domain)", size="sm")
                with gr.Column(scale=2):
                    style_box = gr.Textbox(label="Style prompt", value=prompts.HUM_STYLE_EXAMPLES[1], lines=2)
                    gr.Examples([[s] for s in prompts.HUM_STYLE_EXAMPLES], inputs=[style_box], label="Style examples")
                    hum_duration = gr.Slider(config.DURATION_MIN_S if not config.FAST_MODE else 1, max_duration,
                                             value=default_duration, step=1, label="Duration (seconds)")
                    hum_seed = gr.Number(value=0, precision=0, label="Seed")
                    hum_go = gr.Button("🎻 Turn my melody into music", variant="primary", size="lg")
            with gr.Row():
                hum_in_chroma = gr.Plot(label="Input chromagram")
                hum_out_chroma = gr.Plot(label="Output chromagram")
            with gr.Column(elem_classes="model-c"):
                hum_out = audio_player("MusicGen-Melody output")
                hum_info = gr.Markdown()
                hum_dl = gr.DownloadButton("⬇️ Download WAV", visible=False)
            test_btn.click(test_melody_path, outputs=hum_in)
            hum_go.click(run_hum, inputs=[hum_in, style_box, hum_duration, hum_seed],
                         outputs=[hum_out, hum_in_chroma, hum_out_chroma, hum_info, hum_dl, status])

            melody_examples = [e for e in samples_db.load_metadata() if e["model"] == "melody"]
            if melody_examples:
                with gr.Accordion("Pre-generated examples (play instantly)", open=False):
                    audio_player("Input: synthetic test melody",
                                 value=str(config.SAMPLES_DIR / melody_examples[0]["input_file"]))
                    with gr.Row():
                        for e in melody_examples:
                            audio_player(f"{AI_LABEL}: \"{e['prompt']}\"", value=str(samples_db.clip_path(e)))

        # ------------------------------------------------------------------ Tab 3
        with gr.Tab("🎧 Sample Gallery (instant)"):
            gr.Markdown("Pre-generated clips from `samples/` - they play immediately, no GPU needed. "
                        "Same prompt and seed for both models.")
            with gr.Row():
                g_genre = gr.Dropdown(GENRES, value=GENRES[0], label="Genre")
                g_seed = gr.Dropdown(available_seeds(), value=available_seeds()[0], label="Seed")
            g_header = gr.Markdown()
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="model-a"):
                    g_mg_audio = audio_player("MusicGen")
                    g_mg_mel = gr.Plot(label="Mel-spectrogram")
                    g_mg_info = gr.Markdown()
                with gr.Column(elem_classes="model-b"):
                    g_al_audio = audio_player("AudioLDM 2")
                    g_al_mel = gr.Plot(label="Mel-spectrogram")
                    g_al_info = gr.Markdown()
            gallery_outputs = [g_header, g_mg_audio, g_mg_mel, g_mg_info, g_al_audio, g_al_mel, g_al_info]
            g_genre.change(gallery_view, inputs=[g_genre, g_seed], outputs=gallery_outputs)
            g_seed.change(gallery_view, inputs=[g_genre, g_seed], outputs=gallery_outputs)
            demo.load(gallery_view, inputs=[g_genre, g_seed], outputs=gallery_outputs)

        # ------------------------------------------------------------------ Tab 4
        with gr.Tab("🙈 Blind Listening Test"):
            session = listening_test.build_session(samples_db.load_metadata())
            gr.Markdown("Listen to each clip and rate it from **1 (bad)** to **5 (excellent)** for "
                        "**OVL** - overall quality - and **REL** - how well it matches the prompt. "
                        "The model behind each clip is hidden until you submit. "
                        f"({len(session)} clips: {len(prompts.LISTENING_TEST_PROMPT_IDS)} prompts x 2 models, "
                        "shuffled with a fixed seed.)")
            if not session:
                gr.Markdown("⚠️ No samples yet - run `python scripts/generate_samples.py` first.")
            else:
                listener = gr.Textbox(label="Your name or listener ID", max_lines=1)
                ovl_inputs, rel_inputs = [], []
                clips = listening_test.public_view(session)
                for start in range(0, len(clips), 2):
                    with gr.Row(equal_height=True):
                        for clip in clips[start:start + 2]:
                            with gr.Column(variant="panel"):
                                gr.Markdown(f"**{clip['clip_id']}** - *\"{clip['prompt']}\"*")
                                gr.Audio(value=clip["path"], type="filepath", interactive=False,
                                         label=clip["clip_id"], show_label=False)
                                ovl_inputs.append(gr.Radio([1, 2, 3, 4, 5], label="OVL - overall quality"))
                                rel_inputs.append(gr.Radio([1, 2, 3, 4, 5], label="REL - relevance to the prompt"))
                submit = gr.Button("✅ Submit ratings and reveal the models", variant="primary")
                lt_message = gr.Markdown()
                lt_reveal = gr.Dataframe(visible=False, interactive=False, label="Which model made each clip")
            gr.Markdown(f"#### Results so far - {MEASURED}")
            lt_plot = gr.Plot(label="Mean OVL / REL with 95% confidence intervals")
            lt_table = gr.Dataframe(interactive=False)
            demo.load(listening_results, outputs=[lt_plot, lt_table])
            if session:
                submit.click(make_submit_handler(session), inputs=[listener, *ovl_inputs, *rel_inputs],
                             outputs=[lt_message, lt_reveal, lt_plot, lt_table, listener, *ovl_inputs, *rel_inputs])

        # ------------------------------------------------------------------ Tab 5
        with gr.Tab("📊 Results"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    gr.HTML(f"<div class='label-reported'><b>📄 {REPORTED}</b> - numbers from the papers, "
                            "<b>not</b> measured in this project.</div>")
                    gr.Markdown(f"**Table 1** - {reported_results.TABLE1_SOURCE}. OVL / REL on a 0-100 scale.")
                    gr.Dataframe(reported_results.table1(), interactive=False, wrap=True)
                    gr.Markdown(f"**Table 2** - {reported_results.TABLE2_SOURCE}, common setup "
                                "(all clips resampled to 16 kHz). OVL / REL on a 1-5 scale.")
                    gr.Dataframe(reported_results.table2(), interactive=False, wrap=True)
                    gr.Plot(value=show(figures.figure2_reported()), label="Figure 2 (author-reported)",
                            show_label=False)
                    gr.Markdown("**Key findings (report 4.3, based on the author-reported numbers)**\n\n" +
                                "\n".join(f"- {f}" for f in reported_results.KEY_FINDINGS))
                    gr.Markdown("**Table 3 - summary of strengths** (numbers from Table 2)")
                    gr.Dataframe(reported_results.table3(), interactive=False, wrap=True)
                with gr.Column():
                    gr.HTML(f"<div class='label-measured'><b>🔬 {MEASURED}</b> - computed by "
                            "<code>scripts/evaluate.py</code> from the clips in <code>samples/</code>. Our own prompts "
                            "and checkpoints, so not comparable 1:1 with the MusicCaps tables.</div>")
                    refresh = gr.Button("🔄 Reload measured results", size="sm")
                    m_summary = gr.Dataframe(interactive=False, wrap=True, label="Per model")
                    m_notes = gr.Markdown()
                    m_overview = gr.Plot(label="CLAP score, diversity, generation time")
                    m_bias = gr.Plot(label="Genre-bias check")
                    m_genre_plot = gr.Plot(label="CLAP per genre")
                    m_genre = gr.Dataframe(interactive=False, wrap=True, label="Per genre")
            measured_outputs = [m_summary, m_genre, m_notes, m_overview, m_genre_plot, m_bias]
            refresh.click(measured_tables, outputs=measured_outputs)
            demo.load(measured_tables, outputs=measured_outputs)

        # ------------------------------------------------------------------ Tab 6
        with gr.Tab("🧠 How it works"):
            gr.Plot(value=show(figures.figure1_pipeline()), label="Figure 1 - system pipeline", show_label=False)
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="model-a"):
                    gr.Markdown(MUSICGEN_TEXT)
                with gr.Column(elem_classes="model-b"):
                    gr.Markdown(AUDIOLDM2_TEXT)
            gr.Markdown("#### Comparison of the two approaches (report 2.4)")
            gr.Dataframe(reported_results.architecture_table(), interactive=False, wrap=True)
            gr.Markdown(BANDWIDTH_TEXT)
            bandwidth_plot = gr.Plot(label=f"Average spectrum over all samples - {MEASURED}")
            demo.load(lambda: show(figures.measured_bandwidth(samples_db.load_metadata())), outputs=bandwidth_plot)
            gr.Markdown(ETHICS_TEXT)

        gr.Markdown("<center><small>All generated audio on this page is AI-generated and labelled as such. "
                    "Models: facebook/musicgen-small, cvssp/audioldm2-music, facebook/musicgen-melody, "
                    "laion/clap-htsat-unfused.</small></center>")
    return demo


def launch(share: bool = False, fast: bool = False, host: str = "127.0.0.1", port: int = 7860, **extra):
    """Build and start the demo. Used by `python app.py` and by the Colab notebook."""
    if fast:
        config.set_fast_mode(True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=20)   # one generation at a time on the GPU
    launch_kwargs = {"server_name": host, "server_port": port, "share": share,
                     "allowed_paths": [str(config.SAMPLES_DIR), str(config.OUTPUTS_DIR), str(config.RESULTS_DIR)]}
    if GRADIO_MAJOR >= 6:
        launch_kwargs.update(theme=THEME, css=CSS)
    launch_kwargs.update(extra)
    print(f"Device: {dev.device_summary()}  |  fast mode: {'ON' if config.FAST_MODE else 'off'}")
    return demo.launch(**launch_kwargs)


def main():
    parser = argparse.ArgumentParser(description="Text-to-Music Gradio demo")
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--fast", action="store_true", help="fast mode: shorter clips, fewer diffusion steps")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices on the network")
    args = parser.parse_args()
    launch(share=args.share, fast=args.fast, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
