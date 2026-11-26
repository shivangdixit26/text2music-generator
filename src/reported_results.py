"""
reported_results.py - Tables 1 and 2 of the report.

IMPORTANT: these numbers were NOT measured in this project. They are the
values REPORTED BY THE AUTHORS of the papers on the MusicCaps benchmark:
  Table 1 - Copet et al., "Simple and Controllable Music Generation", NeurIPS 2023 [1]
  Table 2 - Liu et al., "AudioLDM 2: Learning Holistic Audio Generation with
            Self-supervised Pretraining", IEEE/ACM TASLP 2024 [2]
They must always be shown with the label REPORTED_LABEL.
Numbers computed by this project live in results/metrics.json instead.
"""

import pandas as pd

REPORTED_LABEL = "Reported by the authors on MusicCaps"
MEASURED_LABEL = "Measured in this project"

NA = None  # "-" in the report: value not reported

# Table 1 - OVL / REL are human ratings on a 0-100 scale.
TABLE1_SOURCE = "Copet et al. 2023 (MusicGen paper) [1]"
TABLE1 = [
    {"Model": "Riffusion", "FAD": 14.8, "KL": 2.06, "CLAP": 0.19, "OVL": 79.31, "REL": 74.20},
    {"Model": "Mousai", "FAD": 7.5, "KL": 1.59, "CLAP": 0.23, "OVL": 76.11, "REL": 77.35},
    {"Model": "MusicLM", "FAD": 4.0, "KL": NA, "CLAP": NA, "OVL": 80.51, "REL": 82.35},
    {"Model": "Noise2Music", "FAD": 2.1, "KL": NA, "CLAP": NA, "OVL": NA, "REL": NA},
    {"Model": "MusicGen 300M (small - used in this project)", "FAD": 3.1, "KL": 1.28, "CLAP": 0.31, "OVL": 78.43, "REL": 81.11},
    {"Model": "MusicGen 1.5B (medium)", "FAD": 3.4, "KL": 1.23, "CLAP": 0.32, "OVL": 80.74, "REL": 83.70},
    {"Model": "MusicGen 3.3B (large)", "FAD": 3.8, "KL": 1.22, "CLAP": 0.31, "OVL": 84.81, "REL": 82.47},
    {"Model": "MusicGen 1.5B with melody conditioning", "FAD": 5.0, "KL": 1.31, "CLAP": 0.28, "OVL": 81.30, "REL": 81.98},
]

# Table 2 - common evaluation setup (all clips resampled to 16 kHz). OVL / REL on a 1-5 scale.
TABLE2_SOURCE = "Liu et al. 2024 (AudioLDM 2 paper) [2]"
TABLE2 = [
    {"Model": "Ground truth (real recordings)", "FAD": NA, "KL": NA, "CLAP": 0.253, "OVL": 3.82, "REL": 4.26},
    {"Model": "MusicGen-Medium (as reported in [1])", "FAD": 3.40, "KL": 1.23, "CLAP": 0.320, "OVL": NA, "REL": NA},
    {"Model": "MusicGen-Medium (re-run by [2])", "FAD": 4.89, "KL": 1.35, "CLAP": 0.291, "OVL": 3.37, "REL": 3.38},
    {"Model": "AudioLDM-M (previous version)", "FAD": 3.20, "KL": 1.29, "CLAP": 0.360, "OVL": 3.03, "REL": 3.25},
    {"Model": "AudioLDM 2-MSD", "FAD": 4.47, "KL": 1.32, "CLAP": 0.294, "OVL": 3.41, "REL": 3.30},
    {"Model": "AudioLDM 2-Full", "FAD": 3.13, "KL": 1.20, "CLAP": 0.301, "OVL": 3.34, "REL": 3.54},
]

# The two rows used for Figure 2 and Table 3 (head-to-head under the common setup).
FIGURE2_ROWS = {
    "musicgen": "MusicGen-Medium (re-run by [2])",
    "audioldm2": "AudioLDM 2-Full",
}

# Table 3 - summary of strengths (numbers from Table 2, so also author-reported).
TABLE3 = [
    {"Criterion": "Realism (FAD, KL)", "MusicGen": "4.89 / 1.35", "AudioLDM 2": "3.13 / 1.20", "Advantage": "AudioLDM 2"},
    {"Criterion": "Text match (CLAP, REL)", "MusicGen": "0.291 / 3.38", "AudioLDM 2": "0.301 / 3.54", "Advantage": "AudioLDM 2 (slight)"},
    {"Criterion": "Overall quality (OVL)", "MusicGen": "3.37", "AudioLDM 2": "3.34", "Advantage": "Tie"},
    {"Criterion": "Audio bandwidth", "MusicGen": "32 kHz (up to 16 kHz)", "AudioLDM 2": "16 kHz (up to 8 kHz)", "Advantage": "MusicGen"},
    {"Criterion": "Melody control (hum-to-music)", "MusicGen": "Yes (musicgen-melody)", "AudioLDM 2": "No", "Advantage": "MusicGen"},
    {"Criterion": "Generation cost", "MusicGen": "Grows with clip length (50 steps/s)", "AudioLDM 2": "Fixed number of denoising steps", "Advantage": "Depends on clip length"},
]

# Report section 4.3 - key findings, shortened for slides and the app.
KEY_FINDINGS = [
    "**Realism:** under the same conditions AudioLDM 2-Full is closer to real music than MusicGen - "
    "FAD 3.13 vs 4.89 (36% lower) and KL 1.20 vs 1.35.",
    "**Prompt adherence:** the two are close. AudioLDM 2 has slightly higher CLAP (0.301 vs 0.291) "
    "and human relevance (REL 3.54 vs 3.38).",
    "**Perceived quality:** human overall-quality ratings are practically tied (OVL 3.37 vs 3.34), "
    "even though AudioLDM 2's FAD is much better.",
    "**Evaluation setup matters:** MusicGen-Medium scores FAD 3.4 in its own paper but 4.89 when re-run "
    "at 16 kHz by [2]. Resampling to 16 kHz removes MusicGen's high-frequency content.",
    "**FAD vs humans when scaling up:** 300M to 3.3B parameters improves OVL (78.43 to 84.81) "
    "but makes FAD worse (3.1 to 3.8).",
    "**Cost of controllability:** melody conditioning raises FAD from 3.4 to 5.0 and lowers CLAP "
    "from 0.32 to 0.28.",
    "**Limits of CLAP:** real recordings score lower (0.253) than generated music (~0.29-0.36), "
    "so CLAP rewards literal text matching rather than musical quality.",
    "**Progress:** both families are far ahead of early approaches such as Riffusion (FAD 14.8) and Mousai (FAD 7.5).",
]

# Report section 2.4 - comparison of the two approaches.
ARCHITECTURE_TABLE = [
    {"Aspect": "Model family", "MusicGen": "Autoregressive transformer", "AudioLDM 2": "Latent diffusion model"},
    {"Aspect": "Audio representation", "MusicGen": "Discrete EnCodec tokens (4 codebooks, 50 Hz)",
     "AudioLDM 2": "Continuous VAE latent of a mel-spectrogram"},
    {"Aspect": "How audio is produced", "MusicGen": "Token by token, left to right",
     "AudioLDM 2": "Whole clip at once, refined over many denoising steps"},
    {"Aspect": "Text conditioning", "MusicGen": "T5 encoder + cross-attention",
     "AudioLDM 2": "CLAP + FLAN-T5 -> GPT-2 (LOA) + cross-attention"},
    {"Aspect": "Waveform decoder", "MusicGen": "EnCodec decoder", "AudioLDM 2": "VAE decoder + HiFi-GAN vocoder"},
    {"Aspect": "Output sample rate", "MusicGen": "32 kHz (mono)", "AudioLDM 2": "16 kHz (mono)"},
    {"Aspect": "Guidance", "MusicGen": "Classifier-free guidance (3.0)",
     "AudioLDM 2": "Classifier-free guidance (3.5) + negative prompt"},
]


def _frame(rows) -> pd.DataFrame:
    """Rows -> DataFrame, with '-' where the paper gives no value."""
    df = pd.DataFrame(rows)
    return df.astype(object).where(pd.notna(df), "-")


def table1() -> pd.DataFrame:
    """Table 1 (author-reported, OVL/REL 0-100)."""
    return _frame(TABLE1)


def table2() -> pd.DataFrame:
    """Table 2 (author-reported, common setup, OVL/REL 1-5)."""
    return _frame(TABLE2)


def table3() -> pd.DataFrame:
    return pd.DataFrame(TABLE3)


def architecture_table() -> pd.DataFrame:
    return pd.DataFrame(ARCHITECTURE_TABLE)


def figure2_values() -> dict:
    """FAD, OVL and REL of the two head-to-head rows of Table 2 (for Figure 2)."""
    by_name = {row["Model"]: row for row in TABLE2}
    return {key: by_name[name] for key, name in FIGURE2_ROWS.items()}
