# Running this project on a Mac - step by step

This guide takes a Mac from "nothing installed" to "presenting the live demo". Follow the steps in
order. Every step says what you should see when it worked. Commands go in the **Terminal** app
(Cmd + Space, type "Terminal", Enter). Copy each grey block and press Enter.

> **Using an AI coding agent (e.g. Google Antigravity)?** Paste the prompt in
> [MAC_AGENT_PROMPT.md](MAC_AGENT_PROMPT.md). It makes the agent follow this guide, run everything and
> start the demo.
>
> **Short version** (if you have done this before):
> `git clone https://github.com/shivangdixit26/text2music-generator.git && cd text2music-generator && bash setup_mac.sh && bash prepare_mac.sh`
> then `source .venv/bin/activate && python app.py`.

---

## What this project is (30-second summary)

A text-to-music system for the Gen AI mini project (CS3ED13, Rakhi Tiwari, EN23CS301834). One text
prompt goes to two AI models:

- **MusicGen** (Meta): a *transformer* that writes music token by token, like GPT writes text. Output: 32 kHz audio.
- **AudioLDM 2**: a *diffusion model* that starts from noise and cleans it up in 100 steps. Output: 16 kHz audio.

It also turns a **hummed tune** into full music (MusicGen-Melody), **scores** the music (CLAP score,
diversity, generation time, FAD/KL), runs a **blind listening test**, and shows everything in a web app
with 6 tabs. `report.pdf` is the project report; `README.md` is the full documentation.

**What is already done:** all the code, tests, the Colab notebook, the report figures (`results/figures/`)
and the documentation. **What the Mac still does:** download the AI models, generate the sample music,
compute the measured results, and run the demo.

---

## Step 0 - Check the Mac (2 minutes)

| Need | How to check | Why |
|---|---|---|
| **Apple Silicon** (M1, M2, M3, M4) | Apple menu → *About This Mac* → "Chip: Apple M…" | PyTorch for this project has no Intel-Mac version |
| **20 GB free disk** | Apple menu → *About This Mac* → *More Info* → *Storage* | Models ~14 GB + Python libraries ~3 GB |
| **Memory** | Same window, "Memory" | 16 GB or more: everything works. **8 GB: skip MusicGen-Melody** (see Step 3) |
| **Internet** | - | Only needed for Steps 1-3. The demo itself works offline |

On an **Intel Mac**, use the Colab notebook instead (see `README.md` → Google Colab).

---

## Step 1 - Install the tools (10 minutes, once)

**1a. Apple's command-line tools** (includes `git`):

```bash
xcode-select --install
```

A window pops up; click *Install*. If it says "already installed", that is fine.

**1b. Homebrew** (the Mac package manager). Skip if `brew --version` already works:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

At the end it prints two "Next steps" lines starting with `echo` / `eval`. **Run them**, then close and
reopen Terminal.

**1c. Python 3.11** (the version this project is tested with):

```bash
brew install python@3.11
python3.11 --version
```

✅ You should see `Python 3.11.x`.

---

## Step 2 - Get the project and install the libraries (10-20 minutes, once)

```bash
cd ~/Desktop
git clone https://github.com/shivangdixit26/text2music-generator.git
cd text2music-generator
bash setup_mac.sh
```

`setup_mac.sh` creates a private Python environment in `.venv/` and installs the exact library versions
from `requirements.txt` (PyTorch 2.11, Transformers 5.24.1, Diffusers 0.43.0, Gradio 6.32.0, ...).

✅ You should see `torch 2.11.0 | MPS available: True` and `Setup done.`
(MPS = the Mac's GPU. If it says `False`, everything still works on the CPU, only slower.)

**Every time you open a new Terminal window** for this project, first run:

```bash
cd ~/Desktop/text2music-generator
source .venv/bin/activate
```

The prompt then starts with `(.venv)`.

---

## Step 3 - Download the models, test them, build the samples (1-3 hours, once, at home)

One command does it all:

```bash
bash prepare_mac.sh
```

It runs these five steps in order. It is safe to stop with Ctrl+C and run again: downloads resume
and finished clips are skipped.

| # | What it runs | What it does | You should see |
|---|---|---|---|
| 1 | `scripts/download_models.py` | Downloads ~14 GB of model weights into `~/.cache/huggingface` | `done ...` for each model |
| 2 | `scripts/smoke_test.py` | Makes a 3-second clip with every model | `Smoke test passed` |
| 3 | `scripts/generate_samples.py --seeds 0` | 10 prompts × 2 models + 2 hum-to-music examples → `samples/` | `[k/10] ... s for 10.0 s of audio` lines |
| 4 | `scripts/evaluate.py` | CLAP score, diversity, time, bias check → `results/metrics.json` | A table headed `MEASURED IN THIS PROJECT` |
| 5 | `scripts/make_figures.py` | Charts → `results/figures/*.png` | `wrote results/figures/...` lines |

**Options** (put them before the command):

```bash
SKIP_MELODY=1 bash prepare_mac.sh     # 8 GB Mac: leave out MusicGen-Melody (saves 6.2 GB and memory)
SEEDS="0 1 2" bash prepare_mac.sh     # full sample set with 3 seeds (3x longer; enables the diversity metric)
REFERENCE=1 bash prepare_mac.sh       # also fetch 40 Creative-Commons music clips so FAD and KL are computed
```

**How long will it take?** The smoke test prints the time for a 3-second clip. A 10-second clip takes
roughly 3 times that, and Step 3 makes 20 of them. If it is too slow, see *Troubleshooting* below.

**Save the results to GitHub** (so they are never lost and the demo works on any computer):

```bash
git add samples results
git commit -m "Add generated samples and measured results (Mac)"
git push
```

(`git push` asks you to sign in to GitHub the first time. Use a *personal access token* as the
password: GitHub → Settings → Developer settings → Personal access tokens.)

---

## Step 4 - Run the demo

```bash
cd ~/Desktop/text2music-generator
source .venv/bin/activate
python app.py
```

✅ You should see `Running on local URL: http://127.0.0.1:7860`. Open that address in Safari or Chrome.
Stop the app with Ctrl+C in Terminal.

| Variant | Command | When |
|---|---|---|
| Normal | `python app.py` | Default |
| Fast mode | `python app.py --fast` | Live generation is too slow (5-s clips, 25 instead of 100 diffusion steps; a banner says so) |
| Public link | `python app.py --share` | Someone else should open it on their phone/laptop (link valid 72 h) |
| Force CPU | `T2M_DEVICE=cpu python app.py` | The Mac GPU (MPS) gives an error |

### The 6 tabs

| Tab | What it shows | Needs the models? |
|---|---|---|
| 🎵 Text-to-Music (Compare) | Type or click one of the 10 report prompts → MusicGen and AudioLDM 2 side by side, with spectrograms, time and CLAP score | Yes (live) |
| 🎤 Hum-to-Music | Record with the microphone (allow access in the browser) or upload; choose a style; compare the two chromagrams | Yes (live); pre-made examples play instantly |
| 🎧 Sample Gallery | The clips from Step 3, played instantly, both models next to each other | No |
| 🙈 Blind Listening Test | Listeners rate Clip A-J (1-5) without knowing the model; then the models are revealed | No |
| 📊 Results | Left: numbers **reported by the papers**. Right: numbers **measured in this project** (from Step 3) | No |
| 🧠 How it works | Pipeline diagram, both architectures, bandwidth plot, ethics | No |

---

## Presentation-day checklist

1. Charger plugged in; close Chrome tabs, Zoom and other heavy apps (the models share the Mac's memory).
2. **10 minutes before:** start `python app.py`, then generate **one** prompt in the Compare tab. The
   first generation loads the models from disk and is the slowest; after that they stay in memory.
3. Keep the **Sample Gallery** open as a safety net: it plays instantly even if live generation is slow.
4. If memory runs low: press **🧹 Free GPU memory** (top right), or restart with `python app.py --fast`.
5. Internet is **not** needed once Step 3 is done (except for `--share`).

**Two-minute demo script**

1. *Header (15 s):* "The same prompt goes to two families of generative models: a transformer that predicts audio tokens, and a diffusion model that denoises a latent."
2. *Gallery → Rock (30 s):* play both clips. On the spectrograms, MusicGen has energy above the white **8 kHz** line (cymbals); AudioLDM 2 is empty there because 16 kHz audio stops at 8 kHz.
3. *Compare → click the Jazz example → Generate (35 s):* while it runs, say "MusicGen predicts 500 token steps, AudioLDM 2 runs 100 denoising steps". Then point at the generation time, the CLAP score and the "AI-generated" badge.
4. *Hum-to-Music → pre-generated examples (20 s):* the input and output chromagrams show the same note pattern.
5. *Results (20 s):* in the papers, AudioLDM 2 has better FAD (3.13 vs 4.89), but listeners rate both equally (OVL 3.37 vs 3.34). Then our own measured numbers on the right, including the Indian vs Western bias check.

---

## Understanding the code (for the viva)

The flow: **prompt → `src/musicgen_gen.py` or `src/audioldm2_gen.py` → waveform → `src/clap_embed.py` +
`src/metrics.py` → numbers → `app.py` shows them.** Every model module has one main function,
`generate(...)`, that returns `(waveform, sample_rate, seconds_taken)`.

| File | What to say about it |
|---|---|
| `config.py` | All settings from the report in one place: model names, top-k 250, guidance 3.0 / 3.5, 100 steps, negative prompt, durations, fast mode |
| `prompts.py` | The 10 prompts of report section 3.2, word for word (2 are Indian styles for the bias check) |
| `src/device.py` | Chooses CUDA → Apple MPS → CPU; float16 only on NVIDIA; unloads models when memory is short |
| `src/musicgen_gen.py` | MusicGen: T5 text encoder → transformer predicts EnCodec tokens (50 per second) → EnCodec decoder. Timing excludes model loading |
| `src/audioldm2_gen.py` | AudioLDM 2: CLAP + FLAN-T5 → GPT-2 → diffusion U-Net (100 steps) → VAE decoder → HiFi-GAN vocoder. Contains the **GPT-2 fix** (README → Versions) |
| `src/melody_gen.py` | Hum-to-music: cleans the recording (mono, 32 kHz, trims silence, normalises loudness); the model follows its chromagram |
| `src/clap_embed.py` | CLAP turns audio and text into 512-number vectors in the same space; similar meaning = similar direction |
| `src/metrics.py` | The maths: CLAP score (cosine similarity), diversity (cosine distance between seeds), FAD (Fréchet distance), KL |
| `src/listening_test.py` | Blind test: fixed shuffle, hidden model names, ratings to `results/ratings.csv`, mean ± 95% confidence interval |
| `src/reported_results.py` | Tables 1-2 from the papers - always labelled "Reported by the authors", never mixed with our numbers |
| `scripts/*.py` | Command-line steps: smoke test, sample generation, evaluation, figures, downloads |
| `app.py` | The Gradio web app (the 6 tabs) |
| `tests/` | `pytest` checks the maths (e.g. FAD of a set with itself = 0) and the app logic on synthetic data |

To run the tests: `pytest` (should end with `19 passed`).

**Likely viva questions, with short answers**
- *Why is AudioLDM 2 16 kHz and MusicGen 32 kHz?* Different decoders (HiFi-GAN vocoder at 16 kHz vs EnCodec at 32 kHz). By Nyquist, 16 kHz audio holds frequencies up to 8 kHz only.
- *Why does generation time differ?* MusicGen's time grows with clip length (50 token steps per second); AudioLDM 2 always runs 100 denoising steps whatever the length.
- *What is classifier-free guidance?* The model predicts once with the prompt and once without, and pushes the result away from the "no prompt" version (scale 3.0 / 3.5).
- *Why is our FAD different from the paper's?* We use CLAP embeddings and a small Creative-Commons reference set; the papers use VGGish embeddings on MusicCaps. Ours only compares the two models with each other.
- *How do you stop fake numbers?* Paper numbers live only in `reported_results.py` with a "reported" label; measured numbers are only read from `results/metrics.json`, which `evaluate.py` writes.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python3.11` | Step 1c again; then close and reopen Terminal |
| `xcrun: error: invalid active developer path` | Run `xcode-select --install` |
| `MPS available: False` | Update macOS (MPS needs macOS 12.3+). Everything still works on the CPU, more slowly |
| A generation error that mentions MPS | `T2M_DEVICE=cpu python app.py` (CPU is slower but always works) |
| "Out of memory", or the Mac freezes | Close other apps; press **Free GPU memory**; use `python app.py --fast`; on 8 GB use `SKIP_MELODY=1` |
| Generation is very slow | Normal for the first click (model loading). Otherwise use `--fast`, and show the Gallery for the rest |
| "This model's weights are not downloaded yet" | Connect to the internet and run `python scripts/download_models.py` |
| Download stopped half-way | Run the same command again; it resumes |
| `prepare_mac.sh` stopped at the smoke test | Read the `FAIL` line it printed; most often memory (close apps, `SKIP_MELODY=1`) or the internet |
| Gallery says "No clip yet" | Step 3 has not finished; run `bash prepare_mac.sh` again (it continues where it stopped) |
| Results tab says "No measured results yet" | Run `python scripts/evaluate.py` |
| Microphone does not record | Allow microphone access for the browser (System Settings → Privacy & Security → Microphone) and open the app at `http://127.0.0.1:7860` |
| `git push` asks for a password | Use a GitHub personal access token, not your GitHub password |
| Want a clean start | Delete the `.venv` folder and run `bash setup_mac.sh` again (models stay downloaded) |

Everything else (all commands, how the metrics work, why these library versions, differences from the
report) is in **`README.md`**.
