#!/usr/bin/env bash
# prepare_mac.sh - everything the Mac must do once, after `bash setup_mac.sh`:
#   1. download the model weights (~14 GB)      scripts/download_models.py
#   2. smoke-test every model                   scripts/smoke_test.py
#   3. generate the sample set                  scripts/generate_samples.py
#   4. compute the measured metrics             scripts/evaluate.py
#   5. draw the figures                         scripts/make_figures.py
#
# Safe to stop (Ctrl+C) and run again: downloads resume, finished clips are skipped.
#
# Options (environment variables):
#   SEEDS="0 1 2" bash prepare_mac.sh   seeds per prompt (default "0"; 3 seeds = full report set)
#   SKIP_MELODY=1 bash prepare_mac.sh   leave out MusicGen-Melody (8 GB Macs, saves 6.2 GB)
#   REFERENCE=1   bash prepare_mac.sh   also fetch 40 CC-licensed music clips so FAD / KL are computed
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python          # the project's own Python (no need to "activate" inside a script)
if [[ ! -x "$PY" ]]; then
  echo "No .venv found - run 'bash setup_mac.sh' first." >&2
  exit 1
fi

SEEDS="${SEEDS:-0}"
SKIP_MELODY="${SKIP_MELODY:-0}"
REFERENCE="${REFERENCE:-0}"

download_args=()
smoke_args=()
generate_args=()
if [[ "$SKIP_MELODY" == "1" ]]; then
  download_args=(--skip melody)
  smoke_args=(--only musicgen audioldm2 clap ast)
  generate_args=(--no-melody)
fi

step() { echo; echo "=============================================================="; echo "  $1"; echo "=============================================================="; }

step "1/5  Downloading model weights (resumable)"
"$PY" scripts/download_models.py "${download_args[@]+"${download_args[@]}"}"

step "2/5  Smoke test (3-second clip with every model)"
"$PY" scripts/smoke_test.py "${smoke_args[@]+"${smoke_args[@]}"}"

step "3/5  Generating samples (seeds: $SEEDS)"
# shellcheck disable=SC2086  # SEEDS is a space-separated list on purpose
"$PY" scripts/generate_samples.py --seeds $SEEDS "${generate_args[@]+"${generate_args[@]}"}"

if [[ "$REFERENCE" == "1" ]]; then
  step "     Fetching Creative-Commons reference clips for FAD / KL"
  "$PY" scripts/download_reference.py --n 40
fi

step "4/5  Evaluating (measured in this project)"
"$PY" scripts/evaluate.py

step "5/5  Drawing figures"
"$PY" scripts/make_figures.py

echo
echo "All done. Start the demo with:"
echo "  source .venv/bin/activate && python app.py"
echo "Save the results to GitHub with:"
echo "  git add samples results && git commit -m 'Add samples and measured results' && git push"
