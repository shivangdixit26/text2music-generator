# 🎶 Text-to-Music Generation using Generative AI
### Transformer (MusicGen) vs Diffusion (AudioLDM 2)

**Rakhi Tiwari** · Enrollment EN23CS301834 · B.Tech CSE, Semester VII · Course **Gen AI (CS3ED13)**

A working text-to-music system that sends the same prompt to two different families of generative
models, an **autoregressive transformer** (Meta's MusicGen) and a **latent diffusion model**
(AudioLDM 2), and compares them side by side. It also turns a **hummed melody** into a full
arrangement, evaluates the music with **CLAP score, diversity, generation time and FAD / KL**, runs a
**blind listening test**, and puts everything in one **Gradio web demo**. The project report
(`report.pdf`) is the specification.

![Gradio demo - Compare tab with a real MusicGen generation](docs/screenshot_compare.png)

*Compare tab after a real MusicGen generation: audio player, mel-spectrogram, per-clip numbers
(generation time, sample rate, CLAP score) and the spectrum above 8 kHz. Screenshot taken on the
development laptop (RTX 4050) with only MusicGen ticked.*

---

## Contents
1. [Features](#features)
2. [Quick start on a Mac (presentation machine)](#quick-start-on-a-mac-presentation-machine)
3. [Other setups: Windows / Linux GPU, Google Colab](#other-setups)
4. [All commands](#all-commands)
5. [How it works](#how-it-works)
6. [Evaluation metrics](#evaluation-metrics)
7. [Results: reported vs measured](#results)
8. [Where this implementation differs from the report](#where-this-implementation-differs-from-the-report)
9. [Versions, and why they are pinned](#versions-and-why-they-are-pinned)
10. [Reference clips for FAD / KL](#reference-clips-for-fad--kl)
11. [Ethics, limitations and future scope](#ethics-limitations-and-future-scope)
12. [Troubleshooting](#troubleshooting)
13. [Project structure](#project-structure)
14. [References](#references)

---

## Features

| | |
|---|---|
| 🎵 **Text-to-music, side by side** | `facebook/musicgen-small` (32 kHz) and `cvssp/audioldm2-music` (16 kHz) from the same prompt, seed and duration (5-20 s), each with audio player, download button, mel-spectrogram, generation time, sample rate and CLAP score |
| 🎤 **Hum-to-music** | Record with the microphone or upload a file; `facebook/musicgen-melody` follows the melody's chromagram in any text style. The input and output chromagrams are shown next to each other |
| 📊 **Evaluation pipeline** | CLAP score, diversity across seeds, generation time and real-time factor, an Indian-vs-Western genre bias check, energy above 8 kHz, and FAD + KL once reference clips are added |
| 🙈 **Blind listening test** | 5 prompts x 2 models, shuffled and named "Clip A..J"; OVL / REL ratings from 1-5; the model is revealed after submitting; mean ± 95% CI per model |
| 🖥️ **Gradio demo** | 6 tabs, works offline for the Gallery / Results / How-it-works tabs, "Free GPU memory" button, fast mode, public `--share` link |
| 📓 **Colab notebook** | Report Steps 1-6, top to bottom on a free T4 GPU |
| 🏷️ **Honest labels** | Paper numbers are always marked **"Reported by the authors on MusicCaps"**; our own numbers are **"Measured in this project"** and come only from files written by a real run |
| 🤖 **AI-generated label** | On every output in the UI, in every output file name, and inside the WAV metadata |

---

## Quick start on a Mac (presentation machine)

> 📘 **New to the Mac setup? Follow [MAC_INSTRUCTIONS.md](MAC_INSTRUCTIONS.md)**: every step from
> installing Python to the presentation-day checklist, what you should see after each step, a code map
> for the viva, and troubleshooting.

Needs an **Apple Silicon Mac (M1 or newer)**, about **20 GB of free disk**, and **Python 3.11**
(`brew install python@3.11` if `python3.11 --version` fails). PyTorch uses the Apple GPU through **MPS**.

### Once, at home (needs internet; takes 1-3 hours)

```bash
git clone https://github.com/shivangdixit26/text2music-generator.git
cd text2music-generator
bash setup_mac.sh        # creates .venv and installs the pinned libraries
bash prepare_mac.sh      # downloads ~14 GB of models, smoke test, samples, evaluation, figures
```

`prepare_mac.sh` runs `download_models.py` → `smoke_test.py` → `generate_samples.py --seeds 0` →
`evaluate.py` → `make_figures.py`, and can be restarted at any time. Options:
`SKIP_MELODY=1` (8 GB Macs), `SEEDS="0 1 2"` (full sample set), `REFERENCE=1` (enables FAD / KL).

Commit `samples/` and `results/` so they travel with the repository:

```bash
git add samples results && git commit -m "Add generated samples and measured results" && git push
```

### On presentation day

```bash
cd text2music-generator
source .venv/bin/activate
python app.py              # opens http://127.0.0.1:7860
# python app.py --fast     # if live generation feels slow: 5-s clips, 25 diffusion steps
# python app.py --share    # extra public link (e.g. for the examiner's phone)
```

The Gallery, Blind Listening Test, Results and How-it-works tabs play instantly from `samples/` and
`results/`, with no generation needed. Use live generation for one or two prompts.

---

## Other setups

### Windows or Linux with an NVIDIA GPU (developed on Windows 11, RTX 4050 6 GB)

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux: source .venv/bin/activate
# Windows: install the CUDA build of PyTorch first (Linux gets it from PyPI automatically)
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_models.py
python scripts/smoke_test.py
```

AudioLDM 2 and MusicGen-Melody run in float16 on CUDA. A 6 GB GPU cannot hold all models at once,
so `src/device.py` unloads models whenever free VRAM is too low for the next one. Peak VRAM
measured in this project's smoke test on the RTX 4050 (`results/smoke_report_dev_laptop.json`):
MusicGen-small 2.33 GB, CLAP 0.61 GB.

### CPU only

Same as above with the CPU wheel (`--index-url https://download.pytorch.org/whl/cpu` on Windows),
then use fast mode: `python app.py --fast` and `python scripts/generate_samples.py --duration 5 --steps 25 --seeds 0`.

### Google Colab (free T4 GPU) - backup option

Open the notebook straight from GitHub:
[colab.research.google.com/github/shivangdixit26/text2music-generator/blob/main/notebooks/Text2Music_Colab.ipynb](https://colab.research.google.com/github/shivangdixit26/text2music-generator/blob/main/notebooks/Text2Music_Colab.ipynb).
Choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The first cell clones this
repository automatically. The last cells download `text2music_results.zip` (samples + measured results)
and start the demo with a public link.

---

## All commands

| Command | What it does |
|---|---|
| `bash setup_mac.sh` | Mac only: create `.venv`, install pinned libraries, check MPS |
| `bash prepare_mac.sh` | Mac only: download models → smoke test → samples → evaluate → figures (`SKIP_MELODY=1`, `SEEDS="0 1 2"`, `REFERENCE=1`) |
| `python scripts/download_models.py [--skip melody]` | Pre-download all weights (~14 GB) into the Hugging Face cache |
| `python scripts/smoke_test.py [--only musicgen clap] [--steps 100]` | 3-s generation with every model + CLAP + AST; exit code 1 on failure; clips in `outputs/smoke/` |
| `pytest` | Unit tests for the metric maths + offline tests of listening test, evaluation summary, charts and app tabs (synthetic data in a temp folder) |
| `python scripts/generate_samples.py --seeds 0 1 2` | Full sample set: 10 prompts x 2 models x 3 seeds, 10 s, report settings; **resumable** |
| `python scripts/generate_samples.py --seeds 0 --duration 5 --steps 25` | Quick sample set (fast-mode settings) |
| `python scripts/download_reference.py --n 40` | Optional: 40 CC-BY / CC-BY-SA clips from FMA for FAD / KL |
| `python scripts/evaluate.py [--no-kl]` | Metrics → `results/metrics.json`, `metrics.csv`, `metrics_by_genre.csv`, printed table |
| `python scripts/make_figures.py` | Figure 1, Figure 2 and the measured charts → `results/figures/*.png` (200 dpi) |
| `python app.py [--fast] [--share] [--port 7860]` | Gradio demo |
| `python scripts/make_colab_zip.py` | Zip the project for uploading to Colab |
| `T2M_DEVICE=cpu python app.py` | Force a device (`cpu`, `mps` or `cuda`) |

---

## How it works

![Figure 1 - pipeline](results/figures/fig1_pipeline.png)

**Model A - MusicGen (autoregressive transformer).** EnCodec compresses 32 kHz audio into 4 parallel
streams of discrete tokens at 50 frames per second (residual vector quantisation), so 10 s of music =
500 steps instead of 320,000 samples. A frozen T5 encoder embeds the prompt; a transformer decoder
predicts the tokens one step at a time with cross-attention to the text, modelling
p(x₁…x_T | c) = Π p(x_t | x₁…x_{t-1}, c). Sampling uses top-k = 250 and classifier-free guidance 3.0.
The EnCodec decoder turns tokens back into audio. MusicGen-Melody additionally conditions on the
**chromagram** of a reference melody (`src/musicgen_gen.py`, `src/melody_gen.py`).

**Model B - AudioLDM 2 (latent diffusion).** CLAP and FLAN-T5 encode the prompt; GPT-2 translates
them into a "language of audio" (LOA) sequence. A diffusion U-Net starts from Gaussian noise in the
latent space of a VAE and denoises it in 100 steps (guidance 3.5, negative prompt *"low quality,
noise, distorted"*). The VAE decoder produces a mel-spectrogram, and the HiFi-GAN vocoder (a GAN)
produces a 16 kHz waveform. One system therefore combines a **VAE**, a **diffusion model**, a
**GAN** and a **GPT-style transformer** (`src/audioldm2_gen.py`).

| Aspect | MusicGen | AudioLDM 2 |
|---|---|---|
| Model family | Autoregressive transformer | Latent diffusion model |
| Audio representation | Discrete EnCodec tokens (4 codebooks, 50 Hz) | Continuous VAE latent of a mel-spectrogram |
| How audio is produced | Token by token, left to right | Whole clip at once, refined over many denoising steps |
| Text conditioning | T5 encoder + cross-attention | CLAP + FLAN-T5 → GPT-2 (LOA) + cross-attention |
| Waveform decoder | EnCodec decoder | VAE decoder + HiFi-GAN vocoder |
| Output sample rate | 32 kHz (mono) | 16 kHz (mono) |
| Guidance | Classifier-free guidance (3.0) | Classifier-free guidance (3.5) + negative prompt |

**Bandwidth (report 4.4).** 32 kHz audio can contain frequencies up to 16 kHz; 16 kHz audio stops at
8 kHz. The 8-16 kHz band holds cymbals, hi-hats and "air". The app draws both mel-spectrograms on the
same 0-16 kHz axis and plots the average spectrum, so the cutoff is visible.

---

## Evaluation metrics

All in `src/metrics.py` (plain NumPy/SciPy, unit-tested in `tests/test_metrics.py`). Embeddings come
from **CLAP** (`laion/clap-htsat-unfused`): audio resampled to 48 kHz, clips longer than 10 s split into
10-s windows and averaged, all embeddings L2-normalised.

| Metric | Definition | Better |
|---|---|---|
| CLAP score | mean cosine similarity between each clip's audio embedding and its prompt's text embedding | higher |
| Diversity | mean pairwise cosine **distance** between clips of the same prompt with different seeds (≈ 0 = mode collapse) | higher |
| FAD (CLAP embeddings) | ‖μr − μg‖² + Tr(Σr + Σg − 2·sqrtm(Σr Σg)), with ε·I added to both covariances | lower |
| KL (set-level) | KL(mean label distribution of reference clips ‖ mean of generated clips), AudioSet labels from `MIT/ast-finetuned-audioset-10-10-0.4593` | lower |
| Generation time | `time.perf_counter()` around `generate()` only, with GPU synchronisation before and after (CUDA and MPS); model loading excluded | lower |
| Real-time factor | seconds of compute per second of audio | lower |
| Chroma correlation (hum-to-music) | per-frame Pearson correlation of the 12 pitch-class values of input and output (1 = same notes) | higher |
| OVL / REL | blind human ratings 1-5, mean ± 95% CI (Student's t) | higher |

---

## Results

### A. Reported by the authors on MusicCaps (not measured in this project)

**Table 1** - text-to-music results on MusicCaps reported by Copet et al. [1]. OVL / REL on a 0-100 scale.

| Model | FAD ↓ | KL ↓ | CLAP ↑ | OVL ↑ | REL ↑ |
|---|---|---|---|---|---|
| Riffusion | 14.8 | 2.06 | 0.19 | 79.31 | 74.20 |
| Mousai | 7.5 | 1.59 | 0.23 | 76.11 | 77.35 |
| MusicLM | 4.0 | - | - | 80.51 | 82.35 |
| Noise2Music | 2.1 | - | - | - | - |
| MusicGen 300M (small - used in this project) | 3.1 | 1.28 | 0.31 | 78.43 | 81.11 |
| MusicGen 1.5B (medium) | 3.4 | 1.23 | 0.32 | 80.74 | 83.70 |
| MusicGen 3.3B (large) | 3.8 | 1.22 | 0.31 | 84.81 | 82.47 |
| MusicGen 1.5B with melody conditioning | 5.0 | 1.31 | 0.28 | 81.30 | 81.98 |

**Table 2** - common evaluation setup (all clips resampled to 16 kHz), reported by Liu et al. [2]. OVL / REL on a 1-5 scale.

| Model | FAD ↓ | KL ↓ | CLAP ↑ | OVL ↑ | REL ↑ |
|---|---|---|---|---|---|
| Ground truth (real recordings) | - | - | 0.253 | 3.82 | 4.26 |
| MusicGen-Medium (as reported in [1]) | 3.40 | 1.23 | 0.320 | - | - |
| MusicGen-Medium (re-run by [2]) | 4.89 | 1.35 | 0.291 | 3.37 | 3.38 |
| AudioLDM-M (previous version) | 3.20 | 1.29 | 0.360 | 3.03 | 3.25 |
| AudioLDM 2-MSD | 4.47 | 1.32 | 0.294 | 3.41 | 3.30 |
| AudioLDM 2-Full | 3.13 | 1.20 | 0.301 | 3.34 | 3.54 |

![Figure 2 - author-reported](results/figures/fig2_reported_fad_ratings.png)

Key findings (report 4.3): AudioLDM 2-Full is closer to real music (FAD 3.13 vs 4.89, KL 1.20 vs 1.35);
prompt adherence is close (CLAP 0.301 vs 0.291, REL 3.54 vs 3.38); perceived quality is tied (OVL 3.37
vs 3.34); the evaluation setup changes the numbers (MusicGen-Medium: FAD 3.4 in its own paper, 4.89 when
re-run at 16 kHz); and FAD does not track human ratings when models scale up.

### B. Measured in this project

Produced by `scripts/evaluate.py` from the clips in `samples/`, and written to `results/metrics.json`,
`results/metrics.csv` and `results/metrics_by_genre.csv`. The app's **Results** tab and
`scripts/make_figures.py` read those files. **Nothing measured is typed into this README or the
code**: the tables appear once you run `generate_samples.py` and `evaluate.py` (see the Quick start).
These numbers use our own 10 prompts and the small / music checkpoints, so they are **not comparable
1:1** with Tables 1-2.

What `evaluate.py` reports per model and per genre: CLAP score, diversity, generation time, real-time
factor, energy above 8 kHz, the **Indian vs Western** CLAP split (report 5.1), FAD / KL when reference
clips exist, and the chroma correlation of the hum-to-music examples against a baseline.

---

## Where this implementation differs from the report

| Topic | Report | This implementation | Why |
|---|---|---|---|
| FAD embedding | VGGish (standard FAD) | **CLAP embeddings**, labelled "FAD (CLAP embeddings)" everywhere | Same as the report's own Step 3 code; avoids an extra TensorFlow/VGGish dependency. Values are not on the same scale as the papers' FAD |
| FAD reference set | MusicCaps | Optional CC-licensed FMA clips (`download_reference.py`) or your own | MusicCaps is YouTube-only; we do not scrape YouTube |
| KL classifier | Pretrained audio classifier (papers: PaSST, paired per caption) | AST (AudioSet), **set-level** KL (mean distributions) | AST is available in Transformers; our reference clips are not paired with our prompts |
| Small reference sets | - | Warning printed when there are fewer clips than the 512 embedding dimensions | Covariance is rank-deficient then; FAD only compares models on the same reference set |
| AudioLDM 2 language model | `AudioLDM2Pipeline.from_pretrained(...)` | GPT-2 loaded as `GPT2LMHeadModel` and passed in | Required by Transformers ≥ 4.50, see [Versions](#versions-and-why-they-are-pinned) |
| Fast mode | - | `--fast`: max 5-s clips, 25 diffusion steps (instead of 100), clearly bannered in the UI | CPU / small machines |
| Extra metrics | - | Real-time factor, energy above 8 kHz, chroma correlation for hum-to-music | Make report 4.4 and the melody claim measurable |
| CLAP for long clips | - | 10-s windows, averaged | CLAP sees 10 s at a time; avoids random cropping |
| Platform | Colab T4 | Mac (MPS), Windows/Linux CUDA, CPU, and Colab | Presentation from a Mac |
| float16 | Both pipelines in half precision | float16 only for AudioLDM 2 and MusicGen-Melody on CUDA; float32 for MusicGen-small, CLAP and on MPS / CPU | Project specification; MPS is most reliable in float32 |

---

## Versions, and why they are pinned

`requirements.txt` pins every library (`requirements-colab.txt` for Colab keeps Colab's own PyTorch).
Every pinned version has a wheel for **macOS arm64, Windows and Linux on Python 3.11** (checked on PyPI).

| Library | Version | Note |
|---|---|---|
| torch / torchaudio | 2.11.0 | Mac: PyPI build with MPS. Windows CUDA: `--index-url .../cu128` |
| transformers | 5.24.1 | MusicGen, MusicGen-Melody, CLAP, AST, and AudioLDM 2's text encoders |
| diffusers | 0.43.0 | AudioLDM 2 pipeline, already updated for Transformers v5 outputs |
| gradio | 6.32.0 | `theme` / `css` are passed to `launch()` (Gradio 6 API); the app also handles Gradio 5 |
| pandas | 2.2.2 | 3.x was blocked by Windows Smart App Control on the dev laptop; 2.2.2 works everywhere |

**The AudioLDM 2 + Transformers incompatibility (and the fix).** The `cvssp/audioldm2-music` checkpoint
declares its language model as `GPT2Model`. Since Transformers 4.50, `GPT2Model` no longer inherits the
generation helpers that the pipeline's "language of audio" loop calls, so the stock pipeline crashes with
`AttributeError: 'GPT2Model' object has no attribute '_update_model_kwargs_for_generation'`.
`src/audioldm2_gen.py` loads the same weights as `GPT2LMHeadModel` (GPT-2 plus a tied output head) and
passes it to the pipeline. This was checked on the RTX 4050 with Transformers 5.24.1 / Diffusers 0.43.0:
the stock class fails with exactly that error; the fix runs and gives hidden states **identical** to the
original GPT-2 (max difference 0.0). The pipeline still passes `past_key_values`, which Transformers maps to
its new `cache` argument only **until version 5.40**, so keep `transformers` below 5.40 unless Diffusers is
updated too.

**MusicGen-Melody needs torchaudio** (its feature extractor computes the chromagram with it).

---

## Reference clips for FAD / KL

FAD and KL need **real** music to compare with. Put 30 or more royalty-free / Creative-Commons music
clips (about 10 s each, any common format) into `data/reference/`, or run
`python scripts/download_reference.py`, which takes 40 instrumental tracks from the Free Music Archive
(FMA-small, Defferrard et al., ISMIR 2017; Hugging Face `benjamin-paine/free-music-archive-small`). The
script keeps a track only if its own licence allows **derivatives and commercial use** (CC-BY / CC-BY-SA),
cuts a 10-s excerpt and writes `data/reference/ATTRIBUTION.csv`. Without reference clips the app and
`evaluate.py` show **"N/A - add reference clips"**. The folder is git-ignored (third-party audio).

---

## Ethics, limitations and future scope

**Ethics (report 5.1)**
- **Copyright and ownership:** the models learn from existing music; who owns a clip that resembles a
  copyrighted song is legally unsettled. MusicGen was trained on licensed music, but not every model is.
- **Impact on musicians:** cheap background music can reduce income for session musicians and composers,
  but the same tools help musicians sketch ideas (hum-to-music).
- **Bias in training data:** public music data is dominated by Western popular music. The Indian classical
  and Bollywood prompts and the bias check in `evaluate.py` probe this.
- **Misuse and deepfakes:** every output is labelled **AI-generated** on screen, in its file name and in the
  WAV metadata; watermarking such as Meta's AudioSeal can help detect generated audio.

**Limitations and future scope (report 5.2)**
- The papers' head-to-head uses MusicGen-Medium and AudioLDM 2-Full; this demo uses the lighter
  musicgen-small and audioldm2-music.
- Clips are short (≤ 20 s) and mono; longer pieces need sliding-window generation.
- Averaged benchmark scores hide how under-represented genres are handled.
- Our FAD uses CLAP embeddings and a small reference set, and our KL is set-level, so these numbers only
  compare the two models with each other.
- Future work: LoRA fine-tuning of MusicGen on Indian classical music, stereo generation, comparison with
  newer open models such as Stable Audio Open, and the standard VGGish FAD.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Mac: an MPS error during generation | `T2M_DEVICE=cpu python app.py` (slower but reliable). `PYTORCH_ENABLE_MPS_FALLBACK=1` is already set by the code |
| Mac: "out of memory" or very slow | Close other apps, press **Free GPU memory**, use `python app.py --fast`, generate one model at a time. 8 GB Macs should skip MusicGen-Melody |
| Intel Mac | PyTorch 2.11 has no Intel-Mac build; use the Colab notebook (or `pip install torch==2.2.2` at your own risk) |
| "This model's weights are not downloaded yet" | Run `python scripts/download_models.py` once while online |
| Windows: "An Application Control policy has blocked this file" | Windows Smart App Control blocks new, unknown DLLs (it blocked PyTorch on first sight on the dev laptop, then allowed it after its cloud check). Wait a few minutes and try again, or use the Colab notebook |
| `pandas` will not install on Python 3.13 | Use Python 3.11 (`brew install python@3.11`), as `setup_mac.sh` prefers |
| App opens but the Gallery is empty | Run `python scripts/generate_samples.py --seeds 0` (or copy `samples/` from Colab) |

---

## Project structure

```
text2music/
├── README.md  MAC_INSTRUCTIONS.md  PLAN.md  report.pdf  .gitignore
├── requirements.txt  requirements-colab.txt  setup_mac.sh  prepare_mac.sh
├── config.py                  # every setting from the report in one place (+ FAST_MODE)
├── prompts.py                 # the 10 prompts of report 3.2, word for word
├── app.py                     # Gradio demo (6 tabs)
├── src/
│   ├── device.py              # CUDA > MPS > CPU, dtype rule, model registry, memory helpers
│   ├── musicgen_gen.py        # Model A - MusicGen
│   ├── audioldm2_gen.py       # Model B - AudioLDM 2 (with the GPT-2 fix)
│   ├── melody_gen.py          # hum-to-music - MusicGen-Melody
│   ├── audio_utils.py         # load / resample / normalise / save, spectrogram + chromagram plots
│   ├── clap_embed.py          # CLAP audio + text embeddings (48 kHz)
│   ├── ast_labels.py          # AudioSet label distributions (KL)
│   ├── metrics.py             # CLAP score, diversity, FAD, KL, RTF, 95% CI
│   ├── listening_test.py      # blind test: shuffle, save, aggregate, plot
│   ├── reported_results.py    # Tables 1-3 (author-reported) + key findings
│   ├── figures.py             # every chart (Figure 1, Figure 2, measured charts)
│   ├── samples_db.py          # samples/metadata.json helpers
│   └── plot_style.py          # colours and chart style
├── scripts/                   # smoke_test, generate_samples, evaluate, make_figures,
│                              # download_models, download_reference, make_colab_zip
├── notebooks/Text2Music_Colab.ipynb
├── samples/                   # generated clips + metadata.json (committed after you generate them)
├── results/                   # metrics.json/.csv, ratings.csv, figures/
├── data/reference/            # optional real music for FAD / KL (git-ignored)
├── docs/                      # screenshots
└── tests/                     # test_metrics.py, test_offline_pipeline.py
```

---

## References

1. J. Copet et al., "Simple and Controllable Music Generation," NeurIPS, 2023 (MusicGen).
2. H. Liu et al., "AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining," IEEE/ACM TASLP, 2024.
3. A. Défossez et al., "High Fidelity Neural Audio Compression," TMLR, 2023 (EnCodec).
4. Y. Wu et al., "Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation," ICASSP, 2023 (LAION-CLAP).
5. K. Kilgour et al., "Fréchet Audio Distance: A Reference-free Metric for Evaluating Music Enhancement Algorithms," Interspeech, 2019.
6. J. Ho, A. Jain and P. Abbeel, "Denoising Diffusion Probabilistic Models," NeurIPS, 2020.
7. R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR, 2022.
8. J. Kong, J. Kim and J. Bae, "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis," NeurIPS, 2020.
9. J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance," NeurIPS Workshop, 2021.
10. Hugging Face, Transformers and Diffusers documentation, https://huggingface.co/docs.
11. M. Defferrard et al., "FMA: A Dataset for Music Analysis," ISMIR, 2017 (reference clips).
12. Y. Gong, Y.-A. Chung and J. Glass, "AST: Audio Spectrogram Transformer," Interspeech, 2021 (KL classifier).

---

**Author:** Rakhi Tiwari (EN23CS301834), B.Tech CSE Sem VII, Gen AI (CS3ED13).
All generated audio is AI-generated. Model licences (from the Hugging Face model cards): MusicGen and
MusicGen-Melody CC-BY-NC 4.0, AudioLDM 2-music CC-BY-NC-SA 4.0, LAION-CLAP Apache 2.0, AST BSD-3-Clause.
The MusicGen / AudioLDM 2 licences are non-commercial, so this project is for educational use only.
