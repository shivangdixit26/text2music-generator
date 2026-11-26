# Prompt for an AI coding agent on the Mac (e.g. Google Antigravity)

Copy everything below the line into the agent, with this repository open (or let it clone it).

---

You are setting up and demonstrating an existing, finished project on this Mac. The code is complete and
tested; your job is to install it, run it end to end, produce the real sample music and measured results,
and leave the Gradio demo running in the browser. Do not redesign or refactor anything.

**Repository:** https://github.com/shivangdixit26/text2music-generator
**Project:** "Text-to-Music Generation using Generative AI: Transformer (MusicGen) vs Diffusion (AudioLDM 2)",
a Gen AI mini project (Rakhi Tiwari, CS3ED13). Read these first, in this order: `MAC_INSTRUCTIONS.md`
(the step-by-step Mac guide you will follow), `README.md` (full documentation), `PLAN.md` (what is done
and what is left), and skim `report.pdf` (the specification).

## Rules

1. **Do not change working code.** Only fix something that actually fails when you run it, with the
   smallest possible change. For every fix, note the file, the error, and why the change fixes it.
2. **Keep the pinned versions** in `requirements.txt`. Change one only if its install fails on this Mac,
   and then record the reason in README → "Versions". Keep `transformers` below 5.40, and keep the
   `GPT2LMHeadModel` fix in `src/audioldm2_gen.py` (AudioLDM 2 crashes without it).
3. **Never fabricate results.** Measured numbers come only from `results/metrics.json`, written by
   `scripts/evaluate.py`. Numbers from the papers stay labelled "Reported by the authors on MusicCaps".
   Never type a number into a results file, the README or the app by hand.
4. **Never write ratings into `results/ratings.csv`.** Only real human listeners rate clips. When you test
   the Blind Listening Test tab, check that the clips load, but do not submit.
5. **Commands that take a long time** (model downloads ~14 GB, sample generation) must run in the
   background or in a terminal you monitor, not block you. All scripts can be stopped and restarted
   safely: downloads resume, and finished clips are skipped.
6. **Ask me before** anything destructive or irreversible: deleting files outside `.venv`/`outputs`,
   `git push --force`, rewriting git history, changing repository settings, or installing Homebrew
   (it needs my password). Never commit `.venv/`, model caches or `data/reference/` audio.
7. Use the project's own Python: `.venv/bin/python` (or `source .venv/bin/activate` in a terminal).

## Steps

**0. Check the Mac.** Run `uname -m` (must be `arm64`), `sw_vers`, `df -h ~` (need ≥ 20 GB free) and
`sysctl -n hw.memsize` (RAM). If the Mac is Intel (`x86_64`), stop and tell me: PyTorch 2.11 has no Intel-Mac
build, and the Colab notebook is the fallback. If RAM is 8 GB, use `SKIP_MELODY=1` in step 4.

**1. Tools.** Check `git --version`, `brew --version` and `python3.11 --version`. If git is missing, run
`xcode-select --install`. If Homebrew is missing, ask me to install it (it needs my password). Then run
`brew install python@3.11`.

**2. Code + environment.** If this folder is not already the repository, run
`git clone https://github.com/shivangdixit26/text2music-generator.git ~/Desktop/text2music-generator`;
otherwise `git pull`. Then run `bash setup_mac.sh`.
✅ Expect `torch 2.11.0 | MPS available: True` and `Setup done.` If MPS is False, continue: the code
falls back to the CPU, but tell me.

**3. Tests.** `.venv/bin/python -m pytest -q` → expect `19 passed`.

**4. Models, smoke test, samples, evaluation, figures.** Run `bash prepare_mac.sh`, or run its five
steps one by one so you can watch each:
```
.venv/bin/python scripts/download_models.py          # ~14 GB into ~/.cache/huggingface (resumable)
.venv/bin/python scripts/smoke_test.py               # must end with "Smoke test passed"
.venv/bin/python scripts/generate_samples.py --seeds 0
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/make_figures.py
```
- The smoke test generates a 3-s clip with MusicGen, AudioLDM 2, MusicGen-Melody, CLAP and AST, and
  prints the generation time of each. Use those times to estimate step 4c: about 3.3 × the 3-s time per
  10-s clip, × 10 prompts per model. Tell me the estimate.
- If a model fails on the Apple GPU (an MPS error), retry that command with `T2M_DEVICE=cpu` in front,
  then diagnose. Only change code if the error is clearly a bug.
- Keep the report's settings (10-s clips, 100 AudioLDM 2 steps). If the estimate for `--seeds 0` is
  over ~3 hours, ask me before switching to the quick settings
  (`--duration 5 --steps 25`, recorded automatically in `samples/metadata.json`).
- If there is time afterwards, run `generate_samples.py --seeds 0 1 2`, which also enables the diversity
  metric, then rerun `evaluate.py` and `make_figures.py`.
- Optional, for FAD and KL: `.venv/bin/python scripts/download_reference.py --n 40` before `evaluate.py`.

**5. Verify the outputs.**
- `samples/metadata.json` lists 20 text-to-music clips per seed (10 MusicGen + 10 AudioLDM 2), plus 2
  `melody/` examples unless melody was skipped.
- `results/metrics.json` exists and its `"label"` is `"Measured in this project"`.
- `results/figures/measured_*.png` exist. Open two of them and check that they look right.
- `evaluate.py` printed a comparison table. Copy it **exactly** into your final report.

**6. Save the results to GitHub.**
`git add samples results && git commit -m "Add generated samples and measured results (Mac)" && git push`.
If the push asks for credentials, stop and ask me.

**7. Run the demo.** In a terminal that keeps running: `source .venv/bin/activate && python app.py`.
Wait for `Running on local URL: http://127.0.0.1:7860`, then open that URL in the browser (use your browser
tool). Test every tab:
- **🎵 Text-to-Music (Compare):** click the Jazz example prompt, keep both models ticked, click
  *Generate music*. The first run loads the models and is the slowest. Check that both columns show
  audio, a mel-spectrogram, generation time, sample rate (32,000 and 16,000 Hz), CLAP score and the
  "AI-generated" badge, and that the spectrum plot appears.
- **🎤 Hum-to-Music** (skip if melody was skipped): click *Use the test melody*, then *Turn my melody into
  music*. Check both chromagrams and the chroma correlation.
- **🎧 Sample Gallery:** switch between a few genres; both clips should play instantly.
- **🙈 Blind Listening Test:** the 10 clips load. **Do not submit ratings.**
- **📊 Results:** the left side shows the author-reported tables; the right side shows the measured table and
  charts from step 4.
- **🧠 How it works:** the pipeline figure, the architecture text and the bandwidth plot.
- Press **🧹 Free GPU memory** once; the status line should say "memory freed".

If one live generation takes more than ~90 s per model, restart the app with `python app.py --fast`,
which uses 5-s clips and 25 diffusion steps and shows a banner, and tell me. **Leave the app running at
the end.**

## Final report to me

Reply with:
1. ✅ / ❌ for each step 0-7, one line each.
2. The measured-results table from `evaluate.py`, copied exactly, plus the device line.
3. Smoke-test timings per model, and how long the sample generation took in total.
4. Every code or version change you made (file, error, fix). Write "none" if there were none.
5. Anything that did not work, and what you recommend.
6. The exact commands for presentation day (normally:
   `cd ~/Desktop/text2music-generator && source .venv/bin/activate && python app.py`).
