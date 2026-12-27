"""Kiểm thử độc lập cho Module 1 (không phụ thuộc Module 2 & Module 3)."""

import numpy as np

from modules.module1_algorithm import (
    compute_fuzzification_coefficients,
    compute_pairwise_distances,
    initialize_centroids,
    inverse_normalize_data,
    normalize_data,
    project_to_2d,
    run_fcm,
    run_fcmt2i,
    run_mcfcm,
    run_multistart,
)


def _make_dummy_data() -> np.ndarray:
    rng = np.random.default_rng(123)
    c0 = rng.normal([0.0, 0.0, 0.0], 0.4, size=(30, 3))
    c1 = rng.normal([5.0, 5.0, 1.0], 0.6, size=(30, 3))
    c2 = rng.normal([0.0, 6.0, 4.0], 0.5, size=(30, 3))
    return np.vstack([c0, c1, c2])


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised by {fn.__name__}")


def test_pairwise_distances_accuracy():
    X = _make_dummy_data()
    d_fast = compute_pairwise_distances(X)
    d_ref = np.linalg.norm(X[:, np.newaxis, :] - X[np.newaxis, :, :], axis=2)
    assert np.allclose(d_fast, d_ref, rtol=1e-10, atol=1e-10)
    assert np.all(np.diag(d_fast) == 0.0)

    # Dịch chuyển hệ tọa độ lớn vẫn giữ nguyên khoảng cách chính xác
    d_shifted = compute_pairwise_distances(X + 1e6)
    assert np.allclose(d_shifted, d_ref, rtol=1e-8, atol=1e-8)
    print("[PASS][Module 1] test_pairwise_distances_accuracy")


def test_fuzzification_monotonic_and_alpha():
    X = _make_dummy_data()
    m_lin, delta_star = compute_fuzzification_coefficients(X, n_clusters=3, m_L=1.2, m_U=6.0, alpha=1.0)
    m_low_a, _ = compute_fuzzification_coefficients(X, n_clusters=3, m_L=1.2, m_U=6.0, alpha=0.5)
    m_high_a, _ = compute_fuzzification_coefficients(X, n_clusters=3, m_L=1.2, m_U=6.0, alpha=2.5)

    assert m_lin.shape == (90,)
    assert np.isclose(np.min(m_lin), 1.2, atol=1e-6)
    assert np.isclose(np.max(m_lin), 6.0, atol=1e-6)

    order = np.argsort(delta_star)
    assert np.all(np.diff(m_high_a[order]) >= -1e-12)
    # Theo Mục 3.1 bài báo: alpha < 1 lệch về m_U (trung bình cao hơn), alpha > 1 lệch về m_L
    assert np.mean(m_low_a) > np.mean(m_lin) > np.mean(m_high_a)

    # Trường hợp tất cả các điểm trùng nhau -> trả về m_L
    X_same = np.ones((6, 2))
    m_same, d_same = compute_fuzzification_coefficients(X_same, n_clusters=2, m_L=1.5, m_U=4.0)
    assert np.allclose(m_same, 1.5) and np.allclose(d_same, 0.0)
    print("[PASS][Module 1] test_fuzzification_monotonic_and_alpha")


def test_fcm_and_mcfcm_convergence_and_objective():
    X = _make_dummy_data()
    fcm = run_fcm(X, n_clusters=3, m=2.0, seed=42)
    mc = run_mcfcm(X, n_clusters=3, m_L=1.2, m_U=5.0, alpha=1.0, seed=42)

    assert fcm["converged"] and mc["converged"]
    assert np.allclose(np.sum(fcm["membership"], axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.sum(mc["membership"], axis=1), 1.0, atol=1e-6)
    assert np.all(np.diff(fcm["objective_history"]) <= 1e-6)
    assert np.all(np.diff(mc["objective_history"]) <= 1e-6)

    # Kiểm tra final_objective khớp chính xác với (U, V) cuối cùng
    for res in (fcm, mc):
        D_final = np.linalg.norm(X[:, np.newaxis, :] - res["centroids"][np.newaxis, :, :], axis=2)
        j_check = float(np.sum(np.power(res["membership"], res["m_values"][:, np.newaxis]) * (D_final ** 2)))
        assert np.isclose(res["final_objective"], j_check, rtol=1e-10, atol=1e-10)
        assert res["final_objective"] <= res["objective_history"][-1] + 1e-9
    print("[PASS][Module 1] test_fcm_and_mcfcm_convergence_and_objective")


def test_numerical_stability_edge_cases():
    X = _make_dummy_data()
    # m_i cực sát 1^+ và quy mô dữ liệu rất lớn không được phát sinh NaN/Inf
    res_sharp = run_fcm(X * 1e6, n_clusters=3, m=1.0001, seed=42)
    assert np.all(np.isfinite(res_sharp["membership"]))
    assert np.all(np.isfinite(res_sharp["centroids"]))
    assert np.allclose(np.sum(res_sharp["membership"], axis=1), 1.0, atol=1e-6)

    # Điểm trùng tâm khởi tạo (D(i, k) == 0) vẫn phải cho U hợp lệ
    init_v = X[[0, 30, 60]].copy()
    res_zero = run_mcfcm(X, n_clusters=3, m_L=1.2, m_U=4.0, init_centroids=init_v, max_iter=1)
    assert np.all(np.isfinite(res_zero["membership"]))
    assert np.allclose(np.sum(res_zero["membership"], axis=1), 1.0, atol=1e-6)
    print("[PASS][Module 1] test_numerical_stability_edge_cases")


def test_fcmt2i_and_degeneracy():
    X = _make_dummy_data()
    init_v = initialize_centroids(X, n_clusters=3, method="kmeans++", seed=42)

    # Khi m_L == m_U == m, FCMT2I phải suy biến trùng với FCM chuẩn
    fcm = run_fcm(X, n_clusters=3, m=2.0, init_centroids=init_v)
    t2_eq = run_fcmt2i(X, n_clusters=3, m_L=2.0, m_U=2.0, init_centroids=init_v)
    assert np.allclose(t2_eq["centroids"], fcm["centroids"], rtol=1e-6, atol=1e-6)
    assert np.allclose(t2_eq["membership"], fcm["membership"], rtol=1e-6, atol=1e-6)

    # Khoảng [m_L, m_U] thực sự hội tụ và chuẩn hóa hàng U = 1
    t2 = run_fcmt2i(X, n_clusters=3, m_L=1.3, m_U=4.5, init_centroids=init_v)
    assert t2["algorithm"] == "FCMT2I"
    assert t2["converged"]
    assert np.all(np.isfinite(t2["centroids"]))
    assert np.allclose(np.sum(t2["membership"], axis=1), 1.0, atol=1e-6)
    assert t2["delta_star"] is None
    print("[PASS][Module 1] test_fcmt2i_and_degeneracy")


def test_multistart():
    X = _make_dummy_data()
    single = run_mcfcm(X, n_clusters=3, m_L=1.2, m_U=5.0, alpha=1.0, seed=42)
    best = run_multistart(
        X, n_clusters=3, algorithm="mcfcm", n_runs=5, base_seed=42,
        m_L=1.2, m_U=5.0, alpha=1.0,
    )
    assert best["final_objective"] <= single["final_objective"] + 1e-12
    best_t2 = run_multistart(
        X, n_clusters=3, algorithm="fcmt2i", n_runs=3, base_seed=7,
        m_L=1.5, m_U=3.5,
    )
    assert best_t2["algorithm"] == "FCMT2I"
    print("[PASS][Module 1] test_multistart")


def test_preprocessing_and_pca():
    X = _make_dummy_data()
    for mode in ("none", "minmax", "zscore"):
        X_norm, meta = normalize_data(X, mode)
        X_rec = inverse_normalize_data(X_norm, meta)
        assert np.allclose(X_rec, X, rtol=1e-10, atol=1e-10)
        if mode == "minmax":
            assert np.isclose(np.min(X_norm), 0.0) and np.isclose(np.max(X_norm), 1.0)
        if mode == "zscore":
            assert np.allclose(np.mean(X_norm, axis=0), 0.0, atol=1e-10)
            assert np.allclose(np.std(X_norm, axis=0), 1.0, atol=1e-10)

    # Cột hằng không gây chia cho 0
    X_const = np.column_stack([X[:, 0], np.full(X.shape[0], 7.0)])
    X_mm, meta_mm = normalize_data(X_const, "minmax")
    assert np.all(np.isfinite(X_mm))
    assert np.allclose(inverse_normalize_data(X_mm, meta_mm), X_const)

    # PCA 2D trên >2D, 2D, 1D và trường hợp biên 1 mẫu >2 chiều
    X_2d, c_2d, var = project_to_2d(X, [np.mean(X, axis=0, keepdims=True)])
    assert X_2d.shape == (90, 2) and c_2d[0].shape == (1, 2) and len(var) == 2

    X_1d_proj, _, _ = project_to_2d(X[:, :1], [])
    assert X_1d_proj.shape == (90, 2) and np.all(X_1d_proj[:, 1] == 0.0)

    X_single, c_single, var_single = project_to_2d(X[:1], [X[:1]])
    assert X_single.shape == (1, 2) and c_single[0].shape == (1, 2) and len(var_single) == 2
    print("[PASS][Module 1] test_preprocessing_and_pca")


def test_input_validation():
    X = _make_dummy_data()
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, m_L=1.0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, m_L=3.0, m_U=2.0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, alpha=0.0)
    _assert_raises(ValueError, initialize_centroids, X, 3, method="invalid")
    _assert_raises(ValueError, normalize_data, X, mode="invalid_mode")
    _assert_raises(ValueError, run_fcm, X, 3, m=1.0)
    _assert_raises(ValueError, run_mcfcm, X, 3, custom_m=[2.0, 2.0])
    _assert_raises(ValueError, run_multistart, X, 3, algorithm="unknown")
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    _assert_raises(ValueError, run_fcm, X_nan, 3)
    print("[PASS][Module 1] test_input_validation")


if __name__ == "__main__":
    test_pairwise_distances_accuracy()
    test_fuzzification_monotonic_and_alpha()
    test_fcm_and_mcfcm_convergence_and_objective()
    test_numerical_stability_edge_cases()
    test_fcmt2i_and_degeneracy()
    test_multistart()
    test_preprocessing_and_pca()
    test_input_validation()
    print("MODULE 1: ALL TESTS PASSED!")
