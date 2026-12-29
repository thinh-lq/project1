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

    # Kiểm tra final_objective khớp chính xác với (U, V) cuối cùng (kể cả khi dừng do max_iter)
    mc_short = run_mcfcm(X, n_clusters=3, m_L=1.2, m_U=5.0, alpha=1.0, seed=42, max_iter=1)
    assert not mc_short["converged"]
    for res in (fcm, mc, mc_short):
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


def test_worst_case_numerical_and_edge_cases():
    from modules.module1_algorithm.fcm import _karnik_mendel_1d

    # 1. Triệt tiêu số học với outlier cực xa không làm hỏng khoảng cách và m_i
    X_out = np.array([
        [0.0, 0.0], [1e-4, 0.0], [2e-4, 0.0],
        [0.0, 1.0], [1e-1, 1.0], [2e-1, 1.0],
        [1e8, 0.0],
    ])
    d_out = compute_pairwise_distances(X_out)
    assert np.isclose(d_out[0, 1], 1e-4, rtol=1e-12, atol=0.0)
    assert np.isclose(d_out[0, 2], 2e-4, rtol=1e-12, atol=0.0)
    assert np.isclose(d_out[3, 4], 1e-1, rtol=1e-12, atol=0.0)

    X_near_out = np.array([[1e8, 0.0], [1e8 + 1e-2, 0.0], [0.0, 0.0]])
    d_near = compute_pairwise_distances(X_near_out)
    assert np.isclose(d_near[0, 1], 1e-2, rtol=1e-5, atol=0.0)

    # 2. Scale cực nhỏ (1e-200, 1e-16, 1e-14) và cực lớn (1e155, 1e200, 1e307)
    d_big = compute_pairwise_distances(np.array([[0.0, 0.0], [1e155, 0.0], [2e155, 0.0]]))
    assert np.all(np.isfinite(d_big)) and np.isclose(d_big[0, 1], 1e155, rtol=1e-12)
    d_tiny = compute_pairwise_distances(np.array([[0.0, 0.0], [1e-200, 0.0], [2e-200, 0.0]]))
    assert np.all(np.isfinite(d_tiny)) and np.isclose(d_tiny[0, 1], 1e-200, rtol=1e-12)

    X_tiny_m = np.array([[0.0], [1e-16], [2e-16], [4e-16], [8e-16]])
    m_tiny, _ = compute_fuzzification_coefficients(X_tiny_m, n_clusters=2, m_L=1.5, m_U=4.0)
    assert np.isclose(np.min(m_tiny), 1.5) and np.isclose(np.max(m_tiny), 4.0)

    rng = np.random.default_rng(7)
    X_base = np.vstack([
        rng.normal([0.0, 0.0], 0.2, (20, 2)),
        rng.normal([4.0, 0.0], 0.2, (20, 2)),
        rng.normal([8.0, 0.0], 0.2, (20, 2)),
    ])
    for scale in (1e-200, 1e-14, 1e-6, 1e13, 1e155, 1e200):
        Xs = X_base * scale
        res = run_fcm(Xs, n_clusters=3, m=2.0, epsilon=1e-5, seed=42)
        assert res["converged"], f"FCM failed to converge at scale={scale}"
        assert np.all(np.isfinite(res["centroids"]))
        assert np.all(np.isfinite(res["membership"]))
        assert np.allclose(np.sum(res["membership"], axis=1), 1.0, atol=1e-6)
        assert len(np.unique(res["labels"])) == 3

        res_mc = run_mcfcm(Xs, n_clusters=3, m_L=1.3, m_U=4.0, alpha=1.0, seed=42)
        assert res_mc["converged"], f"MC-FCM failed to converge at scale={scale}"
        assert np.all(np.isfinite(res_mc["centroids"]))
        assert np.all(np.isfinite(res_mc["membership"]))
        assert np.all(np.isfinite(res_mc["m_values"]))

        res_t2 = run_fcmt2i(Xs, n_clusters=3, m_L=1.3, m_U=4.0, seed=42)
        assert res_t2["converged"], f"FCMT2I failed to converge at scale={scale}"
        assert np.all(np.isfinite(res_t2["centroids"]))
        assert np.all(np.isfinite(res_t2["membership"]))

    # Scale 1e307 với init_centroids sẵn cũng không sinh NaN ở membership/centroids
    res_307 = run_fcm(X_base * 1e307, n_clusters=3, m=2.0, init_centroids=X_base[[0, 20, 40]] * 1e307)
    assert np.all(np.isfinite(res_307["centroids"]))
    assert np.all(np.isfinite(res_307["membership"]))

    # 3. m / m_U rất lớn (m=100) không đóng băng tâm cụm nhờ log-sum-exp
    res_bigm = run_fcm(X_base, n_clusters=3, m=100.0, init_method="random_uniform", seed=42)
    assert np.all(np.isfinite(res_bigm["centroids"]))
    assert not np.allclose(res_bigm["initial_centroids"], res_bigm["centroids"])

    res_t2_bigm = run_fcmt2i(X_base, n_clusters=3, m_L=2.0, m_U=100.0, init_method="random_uniform", seed=42)
    assert np.all(np.isfinite(res_t2_bigm["centroids"]))
    assert not np.allclose(res_t2_bigm["initial_centroids"], res_t2_bigm["centroids"])

    # 4. KM chính xác ở scale rất nhỏ (ngưỡng dừng tương đối) và trọng số chênh lớn (suffix sum)
    x_t = np.array([0.0, 1e-13, 2e-13, 1e-12])
    wl_t = np.array([0.1, 0.1, 0.1, 0.1])
    wh_t = np.array([0.9, 0.9, 0.9, 0.9])
    vl_t, vr_t = _karnik_mendel_1d(x_t, wl_t, wh_t, fallback=0.0)
    vl_ref, vr_ref = _karnik_mendel_1d(x_t * 1e13, wl_t, wh_t, fallback=0.0)
    assert np.isclose(vl_t, vl_ref * 1e-13, rtol=1e-12)
    assert np.isclose(vr_t, vr_ref * 1e-13, rtol=1e-12)

    arr_w = np.full(100, 0.1)
    arr_w[0] = 1e16
    x_na = np.arange(100, dtype=float)
    vl_na, vr_na = _karnik_mendel_1d(x_na, arr_w, arr_w * 2.0, fallback=0.0)
    assert np.isfinite(vl_na) and np.isfinite(vr_na) and vl_na <= vr_na

    # 5. random_samples không chọn điểm trùng khi đủ điểm phân biệt
    X_dup = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    for s in range(20):
        init_v = initialize_centroids(X_dup, n_clusters=3, method="random_samples", seed=s)
        assert np.unique(init_v, axis=0).shape[0] == 3

    # 6. custom_m không gọi/validate m_L, m_U, alpha thừa
    res_cm = run_mcfcm(X_base, n_clusters=3, m_L=0.5, m_U=0.1, alpha=-1.0, custom_m=[2.0] * len(X_base))
    assert res_cm["delta_star"] is None
    assert res_cm["converged"]

    # 7. m_values được copy độc lập, không alias mảng đầu vào
    m_in = np.full(len(X_base), 2.0)
    res_alias = run_mcfcm(X_base, n_clusters=3, custom_m=m_in)
    m_in[0] = 99.0
    assert res_alias["m_values"][0] == 2.0

    # 8. run_multistart xử lý scale lớn và bỏ qua tham số sai
    best_big = run_multistart(
        X_base * 1e155, n_clusters=3, algorithm="fcm", n_runs=3, base_seed=0, m=2.0
    )
    assert np.all(np.isfinite(best_big["centroids"]))
    assert np.all(np.isfinite(best_big["membership"]))
    print("[PASS][Module 1] test_worst_case_numerical_and_edge_cases")


def test_preprocessing_and_pca_worst_cases():
    # minmax với biên [-1e308, 1e308] không overflow và inverse khôi phục chính xác
    X_mm_ov = np.array([[-1e308, 0.0], [0.0, 0.5], [1e308, 1.0]])
    xn, meta = normalize_data(X_mm_ov, "minmax")
    assert np.all(np.isfinite(xn))
    assert np.allclose(xn[:, 0], [0.0, 0.5, 1.0], atol=1e-12)
    assert np.allclose(inverse_normalize_data(xn, meta), X_mm_ov, rtol=1e-12)

    # zscore ở scale 1e200 và 1e-16 đều hoạt động chính xác
    for scale in (1e-200, 1e-16, 1e200):
        Xz = np.array([[1.0, 0.0], [2.0, 1.0]]) * scale
        xzn, mz = normalize_data(Xz, "zscore")
        assert np.allclose(xzn[:, 0], [-1.0, 1.0], atol=1e-12)
        assert np.allclose(inverse_normalize_data(xzn, mz), Xz, rtol=1e-12)

    # minmax với cột rất nhỏ [1e-16, 5e-16] không bị coi là cột hằng
    X_mm_tiny = np.array([[1e-16, 0.0], [5e-16, 1.0]])
    xt, mt = normalize_data(X_mm_tiny, "minmax")
    assert np.allclose(xt[:, 0], [0.0, 1.0], atol=1e-12)
    assert np.allclose(inverse_normalize_data(xt, mt), X_mm_tiny, rtol=1e-12)

    # project_to_2d: scale 1e200 / 1e-200 và explained_var đúng cho 2D
    X_3d_big = np.array([[0.0, 0.0, 0.0], [1e200, 0.0, 0.0], [0.0, 1e199, 0.0], [0.0, 0.0, 1e198]])
    _, _, var_big = project_to_2d(X_3d_big, [X_3d_big[:1]])
    assert np.all(np.isfinite(var_big)) and var_big[0] > var_big[1] > 0.0

    X_3d_tiny = np.array([[0.0, 0.0, 0.0], [1e-200, 0.0, 0.0], [0.0, 1e-201, 0.0]])
    _, _, var_tiny = project_to_2d(X_3d_tiny, [])
    assert np.all(np.isfinite(var_tiny)) and var_tiny[0] > var_tiny[1]

    X_2d = np.array([[0.0, 0.0], [1.0, 100.0], [2.0, -100.0]])
    _, _, var_2d = project_to_2d(X_2d, [])
    assert var_2d[1] > 0.99 and np.isclose(sum(var_2d), 1.0)

    # PCA với toàn điểm trùng -> [0.0, 0.0] nhất quán
    X_same_3d = np.ones((4, 3))
    _, _, var_same = project_to_2d(X_same_3d, [])
    assert var_same == [0.0, 0.0]
    print("[PASS][Module 1] test_preprocessing_and_pca_worst_cases")


def test_input_validation():
    X = _make_dummy_data()
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, m_L=1.0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, m_L=3.0, m_U=2.0)
    _assert_raises(ValueError, compute_fuzzification_coefficients, X, 3, alpha=0.0)
    _assert_raises(ValueError, initialize_centroids, X, True)
    _assert_raises(ValueError, initialize_centroids, X, 3, method="invalid")
    _assert_raises(ValueError, normalize_data, X, mode="invalid_mode")
    _assert_raises(ValueError, inverse_normalize_data, X, {"mode": "minmax"})
    _assert_raises(ValueError, inverse_normalize_data, np.array([1.0, 2.0]), {"mode": "none"})
    _assert_raises(ValueError, project_to_2d, X, [np.array([[np.nan, 0.0, 0.0]])])
    _assert_raises(ValueError, run_fcm, X, 3, m=1.0)
    _assert_raises(ValueError, run_fcm, X, 3, max_iter=1.9)
    _assert_raises(ValueError, run_fcm, X, 3, max_iter=True)
    _assert_raises(ValueError, run_fcm, np.array([[1 + 2j, 0], [2 + 3j, 0], [3, 0]]), 2)
    _assert_raises(ValueError, run_fcm, [[10**400, 1], [1, 2], [3, 4]], 2)
    _assert_raises(ValueError, run_mcfcm, X, 3, custom_m=[2.0, 2.0])
    _assert_raises(ValueError, run_multistart, X, 3, algorithm="unknown")
    _assert_raises(ValueError, run_multistart, X, 3, algorithm="fcm", m_L=1.5)
    _assert_raises(ValueError, run_multistart, X, 3, algorithm="fcm", n_runs=True)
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
    test_worst_case_numerical_and_edge_cases()
    test_preprocessing_and_pca_worst_cases()
    test_input_validation()
    print("MODULE 1: ALL TESTS PASSED!")
