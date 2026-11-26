#!/usr/bin/env bash
# setup_mac.sh - one-time setup on an Apple Silicon Mac (M1 or newer).
#
#   bash setup_mac.sh            # create .venv and install everything
#
# Needs Python 3.11 (recommended) - install it with `brew install python@3.11`
# if `python3.11 --version` does not work. PyTorch for macOS comes straight
# from PyPI and uses the Apple GPU through MPS.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is for macOS. On Windows/Linux see the README." >&2
  exit 1
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Warning: this is an Intel Mac. PyTorch 2.11 has no Intel-Mac build;" >&2
  echo "use the Colab notebook for generation, or see README > Troubleshooting." >&2
fi

PY=""
for candidate in python3.11 python3.12 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [[ -z "$PY" ]]; then
  echo "Python 3 not found. Install it with: brew install python@3.11" >&2
  exit 1
fi
echo "Using $($PY --version) at $(command -v $PY)"

"$PY" -m venv .venv
VENV_PY=.venv/bin/python     # use the project's own Python directly
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r requirements.txt

"$VENV_PY" - <<'EOF'
import torch
print("torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
EOF

echo
echo "Setup done. Next step (downloads ~14 GB, builds the samples - do it at home):"
echo "  bash prepare_mac.sh"
echo "Then, to start the demo:"
echo "  source .venv/bin/activate && python app.py"
echo "Full guide: MAC_INSTRUCTIONS.md"
