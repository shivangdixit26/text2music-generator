"""
config.py - every setting of the project in one place.

All model names and generation settings come from the project report
(sections 2.2, 2.3, 3.1 and 3.3). If you want to change how the models are
run, change it here and every script, the notebook and the Gradio app pick
it up.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
# T2M_SAMPLES_DIR / T2M_RESULTS_DIR let the tests use a temporary folder, so
# test data can never end up in the real samples/ or results/.
SAMPLES_DIR = Path(os.environ.get("T2M_SAMPLES_DIR", ROOT_DIR / "samples"))   # clips + metadata.json
SAMPLES_METADATA = SAMPLES_DIR / "metadata.json"
RESULTS_DIR = Path(os.environ.get("T2M_RESULTS_DIR", ROOT_DIR / "results"))   # metrics, ratings
FIGURES_DIR = RESULTS_DIR / "figures"         # PNG figures for the slides
REFERENCE_DIR = ROOT_DIR / "data" / "reference"   # optional real music for FAD / KL
OUTPUTS_DIR = ROOT_DIR / "outputs"            # clips made live in the app (git-ignored)

# The ratings file can be redirected (used by the tests so that test ratings
# never end up in the real results file).
RATINGS_CSV = Path(os.environ.get("T2M_RATINGS_CSV", RESULTS_DIR / "ratings.csv"))

# --------------------------------------------------------------------------
# Model A - MusicGen (autoregressive transformer), report section 2.2
# --------------------------------------------------------------------------
MUSICGEN_MODEL_ID = "facebook/musicgen-small"     # ~300M parameters
MUSICGEN_DO_SAMPLE = True
MUSICGEN_TOP_K = 250
MUSICGEN_GUIDANCE_SCALE = 3.0
MUSICGEN_FRAME_RATE = 50      # EnCodec produces 50 token frames per second
# The output sample rate (32 kHz) is read from model.config.audio_encoder.sampling_rate.

# --------------------------------------------------------------------------
# Model B - AudioLDM 2 (latent diffusion), report section 2.3
# --------------------------------------------------------------------------
AUDIOLDM2_MODEL_ID = "cvssp/audioldm2-music"
AUDIOLDM2_NUM_INFERENCE_STEPS = 100
AUDIOLDM2_GUIDANCE_SCALE = 3.5
AUDIOLDM2_NEGATIVE_PROMPT = "low quality, noise, distorted"
AUDIOLDM2_SAMPLE_RATE = 16000  # HiFi-GAN vocoder output rate

# --------------------------------------------------------------------------
# Hum-to-music - MusicGen-Melody, report section 2.2 and Step 4
# Uses the same sampling settings as MusicGen.
# --------------------------------------------------------------------------
MELODY_MODEL_ID = "facebook/musicgen-melody"      # ~1.5B parameters
MELODY_INPUT_SAMPLE_RATE = 32000   # the hummed melody is converted to 32 kHz mono
MELODY_MIN_INPUT_S = 1.0           # shorter recordings are rejected
MELODY_MAX_INPUT_S = 30.0          # the model's chroma condition covers 30 s at most

# --------------------------------------------------------------------------
# Evaluation - report section 2.5 and Step 3
# --------------------------------------------------------------------------
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE = 48000           # CLAP expects 48 kHz audio
CLAP_WINDOW_S = 10.0               # CLAP looks at 10 s at a time; longer clips are windowed

# AudioSet classifier used for the (optional) KL divergence
AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_SAMPLE_RATE = 16000

# FAD needs enough reference clips to estimate a mean and covariance.
MIN_REFERENCE_CLIPS = 30
FAD_EPS = 1e-6                     # small eps*I added to covariances for stability

# --------------------------------------------------------------------------
# Durations and seeds
# --------------------------------------------------------------------------
DURATION_MIN_S = 5
DURATION_MAX_S = 20
DURATION_DEFAULT_S = 10
DEFAULT_SEEDS = [0, 1, 2]

# Loudness: every output is peak-normalised to about -1 dBFS before saving,
# so that the two models are compared at a similar loudness.
OUTPUT_PEAK_DBFS = -1.0

# --------------------------------------------------------------------------
# FAST MODE - for CPU-only or low-VRAM machines
# Shorter clips and fewer diffusion steps. Turn on with `python app.py --fast`
# or the environment variable T2M_FAST_MODE=1. The app shows a banner when on.
# --------------------------------------------------------------------------
FAST_MODE = os.environ.get("T2M_FAST_MODE", "0") == "1"
FAST_MAX_DURATION_S = 5
FAST_AUDIOLDM2_STEPS = 25


def set_fast_mode(enabled: bool) -> None:
    """Switch fast mode on or off for the whole program."""
    global FAST_MODE
    FAST_MODE = bool(enabled)


def audioldm2_steps() -> int:
    """Number of denoising steps to use right now (100, or fewer in fast mode)."""
    return FAST_AUDIOLDM2_STEPS if FAST_MODE else AUDIOLDM2_NUM_INFERENCE_STEPS


def clamp_duration(duration_s: float) -> float:
    """Keep a requested duration inside the allowed range (5-20 s, or 5 s max in fast mode)."""
    max_s = FAST_MAX_DURATION_S if FAST_MODE else DURATION_MAX_S
    return float(min(max(duration_s, 1.0), max_s))


# --------------------------------------------------------------------------
# Display names used in tables, plots and the app
# --------------------------------------------------------------------------
MODEL_NAMES = {
    "musicgen": "MusicGen (small)",
    "audioldm2": "AudioLDM 2 (music)",
    "melody": "MusicGen-Melody",
}
MODEL_IDS = {
    "musicgen": MUSICGEN_MODEL_ID,
    "audioldm2": AUDIOLDM2_MODEL_ID,
    "melody": MELODY_MODEL_ID,
}
