# PLAN – Text-to-Music Generation (MusicGen vs AudioLDM 2)

Specification: `report.pdf` (Rakhi Tiwari, EN23CS301834, Gen AI CS3ED13).

## Target setup (detected)

| Item | Value |
|---|---|
| Machine | Development: Windows 11 laptop. **Presentation: Apple Silicon Mac** (pulled from GitHub) |
| GPU | Dev: NVIDIA GeForce RTX 4050 Laptop, 6 GB VRAM (CUDA). Mac: Apple GPU via MPS |
| Python | 3.11 in `.venv/` (every pinned wheel exists for macOS arm64, Windows and Linux) |
| Also supported | CPU-only machines (`--fast`), Google Colab T4 (notebook) |

6 GB is enough for one big model at a time. Generation modules therefore load
lazily, and `src/device.py` unloads other models when free VRAM (or, on a Mac,
free unified memory) is too low for the next one.

Notes from development:
- Windows Smart App Control blocked PyTorch / torchaudio / pandas 3 DLLs on first
  sight; PyTorch and torchaudio were allowed a few minutes later. pandas is pinned
  to 2.2.2. The code still imports without PyTorch, and the app then shows an
  offline banner.
- The user asked for no large local model downloads, so the dev laptop verified
  MusicGen + CLAP for real (cached weights) and the AudioLDM 2 GPT-2 fix on its
  cached language model. The full run (all models, sample set) happens on the Mac
  (or Colab).

## Folder structure

```
text2music/
├── README.md  PLAN.md  requirements.txt  .gitignore  report.pdf
├── config.py                  # every setting from the report, plus FAST_MODE
├── prompts.py                 # 10 prompts of report §3.2 (word for word)
├── src/
│   ├── device.py              # CUDA > MPS > CPU, dtype rule, model registry, free memory
│   ├── audio_utils.py         # load / mono / resample / normalise / save, plots
│   ├── musicgen_gen.py        # Model A  (facebook/musicgen-small)
│   ├── audioldm2_gen.py       # Model B  (cvssp/audioldm2-music)
│   ├── melody_gen.py          # Hum-to-music (facebook/musicgen-melody)
│   ├── clap_embed.py          # CLAP audio + text embeddings (48 kHz, L2-normalised)
│   ├── ast_labels.py          # AudioSet label distributions for KL (MIT/ast-…)
│   ├── metrics.py             # pure maths: CLAP score, diversity, FAD, KL, RTF
│   ├── listening_test.py      # blind OVL/REL test: shuffle, save, aggregate, plot
│   └── reported_results.py    # Tables 1 & 2 (author-reported, never "measured")
├── scripts/
│   ├── smoke_test.py          # 3-s run of every model, non-zero exit on failure
│   ├── generate_samples.py    # 10 prompts x 2 models x seeds -> samples/ (resumable)
│   ├── evaluate.py            # samples/ -> results/metrics.json + .csv + table
│   ├── make_figures.py        # Fig 1, Fig 2 (reported), measured charts (200 dpi)
│   └── download_reference.py  # optional: openly licensed clips for FAD/KL
├── app.py                     # Gradio demo (6 tabs)
├── notebooks/Text2Music_Colab.ipynb   # report Steps 1-6
├── samples/  data/reference/  results/  outputs/ (git-ignored)
└── tests/test_metrics.py
```

## Build order (each stage is run and checked before the next)

1. **Environment.** venv, CUDA PyTorch, then transformers / diffusers / gradio and the rest.
   Find a version set where all 4 models load and run, then pin it in `requirements.txt`.
2. **Foundations.** `config.py`, `prompts.py`, `src/device.py`, `src/audio_utils.py`.
3. **Generators.** `musicgen_gen.py`, `audioldm2_gen.py`, `melody_gen.py`.
4. **Embeddings and metrics.** `clap_embed.py`, `ast_labels.py`, `metrics.py`, plus `tests/test_metrics.py` (pytest).
5. **Smoke test.** `scripts/smoke_test.py` must pass for MusicGen, AudioLDM 2, MusicGen-Melody and CLAP.
6. **Sample set.** `scripts/generate_samples.py` (10 prompts x 2 models x 3 seeds, 10 s), plus
   two pre-made hum-to-music examples from a synthetic test melody.
7. **Evaluation.** `scripts/evaluate.py` gives per-model and per-genre CLAP, diversity, time, RTF,
   the Indian vs Western split, energy above 8 kHz and FAD/KL (only when reference clips exist).
8. **Figures.** `scripts/make_figures.py`.
9. **Listening test.** `src/listening_test.py`.
10. **Gradio app.** `app.py`. Test every tab through the Gradio API: compare, hum, gallery, blind test, results, how-it-works.
11. **Notebook.** Validate the JSON and execute it locally in test mode with `nbconvert`.
12. **Docs.** README with a screenshot, reported vs measured results, CLAP-FAD note, ethics, limitations.

## Rules kept throughout

- Numbers from Tables 1 and 2 are always labelled **"Reported by the authors on MusicCaps"**.
- Numbers computed here are labelled **"Measured in this project"** and always come from
  `results/metrics.json`, written by a real run. Nothing measured is hard-coded.
- FAD here uses CLAP embeddings and is labelled **"FAD (CLAP embeddings)"**. The report's FAD uses VGGish.
- Ratings in `results/ratings.csv` only ever come from real listeners. Tests use a temporary file.

## Task list

- [x] 1 Environment + pinned requirements (wheels checked for macOS arm64 / Windows / Linux)
- [x] 2 Foundations
- [x] 3 Generators (AudioLDM 2 GPT-2 fix verified on the cached language model)
- [x] 4 Embeddings, metrics, unit tests (`pytest`: 19 passed)
- [~] 5 Smoke test: MusicGen + CLAP pass on the RTX 4050; AudioLDM 2, Melody and AST to be run on the Mac
- [ ] 6 Sample set generated -> on the Mac: `python scripts/generate_samples.py --seeds 0`
- [ ] 7 Evaluation written to results/ -> on the Mac: `python scripts/evaluate.py`
- [x] 8 Figures (Figure 1 + Figure 2 rendered; measured charts appear after step 7)
- [x] 9 Listening test module
- [x] 10 Gradio app: every tab driven through its API (live MusicGen, synthetic gallery data)
- [x] 11 Colab notebook (schema valid, all cells compile, references checked)
- [x] 12 README, .gitignore, reported/measured labels
