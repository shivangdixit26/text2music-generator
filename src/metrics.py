"""
metrics.py - the evaluation maths (report section 2.5 and Step 3).

Everything here is plain NumPy / SciPy working on embeddings or probability
vectors, so it can be unit-tested without loading any model
(see tests/test_metrics.py).

  * CLAP score   - text-audio alignment, higher is better
  * Diversity    - average pairwise cosine DISTANCE between clips of the same
                   prompt (different seeds); near 0 means mode collapse
  * FAD          - Frechet distance between two Gaussians fitted to embeddings,
                   lower is better. Here computed on CLAP embeddings
                   ("FAD (CLAP embeddings)"); the papers use VGGish embeddings.
  * KL           - KL divergence between AudioSet label distributions, lower is better
  * Real-time factor - seconds of compute per second of audio
"""

import warnings
from itertools import combinations

import numpy as np
import scipy.linalg
import scipy.stats


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Scale every row to length 1."""
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def cosine_similarity_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between row i of `a` and row i of `b`, for every i."""
    return (l2_normalize(a) * l2_normalize(b)).sum(axis=-1)


def clap_score(audio_emb: np.ndarray, text_emb: np.ndarray) -> float:
    """
    CLAP score = mean over clips of cos(E_text(prompt), E_audio(clip)).
    Row i of `audio_emb` must belong to the prompt in row i of `text_emb`.
    """
    return float(cosine_similarity_rows(audio_emb, text_emb).mean())


def diversity(embs: np.ndarray) -> float:
    """
    Average pairwise cosine distance (1 - cosine similarity) between the
    embeddings of clips made from the SAME prompt with different seeds.
    0 = all clips identical (mode collapse). Needs at least 2 clips.
    """
    embs = l2_normalize(embs)
    if len(embs) < 2:
        return float("nan")
    distances = [1.0 - float(embs[i] @ embs[j]) for i, j in combinations(range(len(embs)), 2)]
    return float(np.mean(distances))


def frechet_distance(mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray,
                     eps: float = 1e-6) -> float:
    """
    Frechet distance between N(mu1, cov1) and N(mu2, cov2):
        ||mu1 - mu2||^2 + Tr(cov1 + cov2 - 2 * sqrtm(cov1 @ cov2))
    A small eps * I is added to both covariances so the square root is stable.
    """
    dim = len(mu1)
    cov1 = cov1 + eps * np.eye(dim)
    cov2 = cov2 + eps * np.eye(dim)
    covmean = scipy.linalg.sqrtm(cov1 @ cov2)
    covmean = np.real(covmean)        # tiny imaginary parts are numerical noise
    diff = mu1 - mu2
    value = diff @ diff + np.trace(cov1 + cov2 - 2.0 * covmean)
    return float(max(value, 0.0))     # clip tiny negative rounding errors to 0


def fad(ref_emb: np.ndarray, gen_emb: np.ndarray, eps: float = 1e-6):
    """
    Frechet Audio Distance between a set of reference embeddings and a set of
    generated embeddings (rows = clips).

    Returns (fad_value, list_of_warnings). A warning is added when a set has
    fewer clips than embedding dimensions: its covariance is then rank-deficient
    and the FAD value is only a rough indication.
    """
    ref_emb = np.asarray(ref_emb, dtype=np.float64)
    gen_emb = np.asarray(gen_emb, dtype=np.float64)
    notes = []
    dim = ref_emb.shape[1]
    for name, emb in (("reference", ref_emb), ("generated", gen_emb)):
        if len(emb) < 2:
            raise ValueError(f"FAD needs at least 2 {name} clips, got {len(emb)}.")
        if len(emb) < dim:
            notes.append(f"Only {len(emb)} {name} clips for {dim}-dimensional embeddings: "
                         f"the covariance is rank-deficient, so FAD is unreliable "
                         f"(use it to compare models on the same reference set, not as an absolute number).")
    mu_r, cov_r = ref_emb.mean(axis=0), np.cov(ref_emb, rowvar=False)
    mu_g, cov_g = gen_emb.mean(axis=0), np.cov(gen_emb, rowvar=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # sqrtm may warn about singular matrices
        value = frechet_distance(mu_r, cov_r, mu_g, cov_g, eps=eps)
    return value, notes


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """KL(p || q) = sum p * log(p / q) for two probability vectors."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def set_kl(ref_probs: np.ndarray, gen_probs: np.ndarray) -> float:
    """
    KL between the AVERAGE label distribution of the reference clips and that
    of the generated clips: KL(mean(ref) || mean(gen)).

    The papers compare each generated clip with the real clip of the same
    caption (paired). Our reference clips are not paired with our prompts, so
    we compare the two sets as a whole.
    """
    return kl_divergence(np.mean(ref_probs, axis=0), np.mean(gen_probs, axis=0))


def real_time_factor(generation_seconds: float, audio_seconds: float) -> float:
    """Seconds of compute per second of audio. Below 1.0 = faster than real time."""
    return float(generation_seconds / audio_seconds) if audio_seconds > 0 else float("nan")


def mean_ci95(values) -> tuple:
    """
    Mean and the half-width of its 95% confidence interval (Student's t).
    Returns (mean, half_width); half_width is NaN for fewer than 2 values.
    """
    values = np.asarray([v for v in values if v == v], dtype=np.float64)  # drop NaN
    if len(values) == 0:
        return float("nan"), float("nan")
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan")
    sem = values.std(ddof=1) / np.sqrt(len(values))
    t = scipy.stats.t.ppf(0.975, df=len(values) - 1)
    return mean, float(t * sem)
