"""Kiểm thử độc lập cho Module 1 (không phụ thuộc Module 2 & Module 3)."""

import numpy as np

from modules.module1_algorithm import (
    compute_fuzzification_coefficients,
    normalize_data,
    project_to_2d,
    run_fcm,
    run_mcfcm,
)


def _make_dummy_data() -> np.ndarray:
    rng = np.random.default_rng(123)
    c0 = rng.normal([0.0, 0.0, 0.0], 0.4, size=(30, 3))
    c1 = rng.normal([5.0, 5.0, 1.0], 0.6, size=(30, 3))
    c2 = rng.normal([0.0, 6.0, 4.0], 0.5, size=(30, 3))
    return np.vstack([c0, c1, c2])


def test_fuzzification_monotonic():
    X = _make_dummy_data()
    m_vals, delta_star = compute_fuzzification_coefficients(X, n_clusters=3, m_L=1.2, m_U=6.0, alpha=1.5)
    assert m_vals.shape == (90,)
    assert np.isclose(np.min(m_vals), 1.2, atol=1e-6)
    assert np.isclose(np.max(m_vals), 6.0, atol=1e-6)
    order = np.argsort(delta_star)
    assert np.all(np.diff(m_vals[order]) >= -1e-12)
    print("[PASS][Module 1] test_fuzzification_monotonic")


def test_fcm_and_mcfcm_convergence():
    X = _make_dummy_data()
    fcm = run_fcm(X, n_clusters=3, m=2.0, seed=42)
    mc = run_mcfcm(X, n_clusters=3, m_L=1.2, m_U=5.0, alpha=1.0, seed=42)

    assert fcm["converged"] and mc["converged"]
    assert np.allclose(np.sum(fcm["membership"], axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.sum(mc["membership"], axis=1), 1.0, atol=1e-6)
    assert np.all(np.diff(fcm["objective_history"]) <= 1e-6)
    assert np.all(np.diff(mc["objective_history"]) <= 1e-6)
    print("[PASS][Module 1] test_fcm_and_mcfcm_convergence")


def test_preprocessing_and_pca():
    X = _make_dummy_data()
    X_mm, _ = normalize_data(X, "minmax")
    assert np.isclose(np.min(X_mm), 0.0) and np.isclose(np.max(X_mm), 1.0)
    X_2d, c_2d, var = project_to_2d(X, [np.mean(X, axis=0, keepdims=True)])
    assert X_2d.shape == (90, 2) and c_2d[0].shape == (1, 2) and len(var) == 2
    print("[PASS][Module 1] test_preprocessing_and_pca")


if __name__ == "__main__":
    test_fuzzification_monotonic()
    test_fcm_and_mcfcm_convergence()
    test_preprocessing_and_pca()
    print("MODULE 1: ALL TESTS PASSED!")
