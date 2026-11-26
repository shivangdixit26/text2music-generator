"""
Unit tests for the metric maths, using synthetic data (no models needed).

Run with:  pytest
"""

import numpy as np
import pytest

from src import metrics


def random_embeddings(n=400, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim))


# ---------------- FAD ----------------

def test_fad_of_a_set_with_itself_is_zero():
    emb = random_embeddings()
    value, notes = metrics.fad(emb, emb)
    assert value == pytest.approx(0.0, abs=1e-4)
    assert notes == []  # 400 clips > 16 dimensions: no warning


def test_fad_of_shifted_gaussian_equals_squared_shift():
    # Same covariance, mean moved by d -> FAD = ||d||^2.
    emb = random_embeddings()
    shift = np.zeros(emb.shape[1])
    shift[0] = 3.0
    value, _ = metrics.fad(emb, emb + shift)
    assert value == pytest.approx(9.0, rel=1e-3)


def test_fad_is_symmetric_and_positive():
    a, b = random_embeddings(seed=1), random_embeddings(seed=2) * 1.5
    fad_ab, _ = metrics.fad(a, b)
    fad_ba, _ = metrics.fad(b, a)
    assert fad_ab > 0
    assert fad_ab == pytest.approx(fad_ba, rel=1e-4)


def test_fad_warns_when_fewer_clips_than_dimensions():
    a, b = random_embeddings(n=10, dim=32), random_embeddings(n=10, dim=32, seed=5)
    _, notes = metrics.fad(a, b)
    assert len(notes) == 2 and "rank-deficient" in notes[0]


# ---------------- cosine / CLAP score ----------------

def test_orthogonal_embeddings_have_cosine_zero():
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
    assert metrics.cosine_similarity_rows(a, b) == pytest.approx([0.0, 0.0])
    assert metrics.clap_score(a, b) == pytest.approx(0.0)


def test_identical_embeddings_have_clap_score_one():
    a = random_embeddings(n=5)
    assert metrics.clap_score(a, a * 2.0) == pytest.approx(1.0)


# ---------------- diversity ----------------

def test_identical_embeddings_have_zero_diversity():
    one = random_embeddings(n=1)[0]
    same = np.stack([one, one, one])
    assert metrics.diversity(same) == pytest.approx(0.0, abs=1e-9)


def test_orthogonal_embeddings_have_diversity_one():
    assert metrics.diversity(np.eye(3)) == pytest.approx(1.0)


def test_diversity_needs_two_clips():
    assert np.isnan(metrics.diversity(np.ones((1, 4))))


# ---------------- KL ----------------

def test_kl_of_identical_distributions_is_zero():
    p = np.array([0.2, 0.3, 0.5])
    assert metrics.kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)


def test_kl_matches_hand_computation():
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    expected = 0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1)
    assert metrics.kl_divergence(p, q) == pytest.approx(expected)


def test_set_kl_uses_mean_distributions():
    ref = np.array([[1.0, 0.0], [0.0, 1.0]])         # mean [0.5, 0.5]
    gen = np.array([[0.5, 0.5], [0.5, 0.5]])         # mean [0.5, 0.5]
    assert metrics.set_kl(ref, gen) == pytest.approx(0.0, abs=1e-8)


# ---------------- timing / statistics ----------------

def test_real_time_factor():
    assert metrics.real_time_factor(20.0, 10.0) == pytest.approx(2.0)


def test_mean_ci95():
    mean, half = metrics.mean_ci95([3, 4, 5])
    assert mean == pytest.approx(4.0)
    # t(0.975, df=2) = 4.303, sem = 1/sqrt(3)
    assert half == pytest.approx(4.302653 / np.sqrt(3), rel=1e-4)
    assert np.isnan(metrics.mean_ci95([4])[1])
