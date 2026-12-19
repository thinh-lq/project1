"""
Module 1 — Phần 2: Cài đặt thuật toán FCM chuẩn (Mục 2.1), MC-FCM (Mục 3.2),
FCMT2I (Hwang & Rhee 2007, dùng để so sánh trong Bảng 2–6 bài báo Khang et al., 2020),
và bộ chạy đa khởi tạo (multi-start) theo khuyến nghị của cả hai bài báo.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .fuzzification import _validate_data_matrix, compute_fuzzification_coefficients

_VALID_INIT_METHODS = ("kmeans++", "random_samples", "random_uniform")


def initialize_centroids(
    X: np.ndarray,
    n_clusters: int,
    method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Khởi tạo C tâm cụm ban đầu V^(0)."""
    arr = _validate_data_matrix(X)
    n_samples, n_features = arr.shape
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1 or n_clusters > n_samples:
        raise ValueError(f"n_clusters must be an integer between 1 and {n_samples}.")
    if method not in _VALID_INIT_METHODS:
        raise ValueError(f"Unknown init method '{method}'. Expected one of {_VALID_INIT_METHODS}.")

    n_clusters = int(n_clusters)
    rng = np.random.default_rng(seed)

    if method == "random_samples":
        indices = rng.choice(n_samples, size=n_clusters, replace=False)
        return arr[indices].copy()

    if method == "random_uniform":
        mins = np.min(arr, axis=0)
        maxs = np.max(arr, axis=0)
        return rng.uniform(mins, maxs, size=(n_clusters, n_features))

    # Mặc định: k-means++ để hội tụ ổn định
    centroids = np.empty((n_clusters, n_features), dtype=float)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = arr[first_idx]

    for c in range(1, n_clusters):
        dists_sq = np.min(
            np.sum((arr[:, np.newaxis, :] - centroids[np.newaxis, :c, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists_sq))
        if total <= 0.0:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = dists_sq / total
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = arr[next_idx]
    return centroids


def _update_membership(
    X: np.ndarray,
    V: np.ndarray,
    m_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Công thức (2) cho FCM và Công thức (10) cho MC-FCM:
        U(i, k) = [ sum_{j=1}^C (D(i, k) / D(i, j))^(2 / (m_i - 1)) ]^(-1)

    Dùng tỷ số chuẩn hóa log(D(i, k) / min_j D(i, j)) >= 0 để tuyệt đối tránh
    tràn số / NaN ngay cả khi m_i tiến sát 1^+ hoặc khoảng cách rất lớn/nhỏ.
    """
    diff = X[:, np.newaxis, :] - V[np.newaxis, :, :]
    D = np.linalg.norm(diff, axis=2)

    n_samples, n_clusters = D.shape
    U = np.zeros((n_samples, n_clusters), dtype=float)

    zero_mask = D <= 1e-12
    has_zero = np.any(zero_mask, axis=1)

    if np.any(has_zero):
        for i in np.where(has_zero)[0]:
            z_cols = zero_mask[i]
            U[i, z_cols] = 1.0 / float(np.sum(z_cols))

    non_zero_rows = np.where(~has_zero)[0]
    if len(non_zero_rows) > 0:
        D_nz = D[non_zero_rows]
        min_D = np.min(D_nz, axis=1, keepdims=True)
        log_ratio = np.log(D_nz / min_D)  # >= 0; bằng 0 tại tâm gần nhất
        exponents = (2.0 / (m_vec[non_zero_rows] - 1.0))[:, np.newaxis]
        # Tránh 0.0 * inf = NaN trong IEEE-754 khi m_i cực sát 1^+
        with np.errstate(over="ignore", invalid="ignore"):
            log_weights = np.where(log_ratio == 0.0, 0.0, -exponents * log_ratio)
        weights = np.exp(log_weights)
        U[non_zero_rows] = weights / np.sum(weights, axis=1, keepdims=True)

    return U, D


def _update_centroids(
    X: np.ndarray,
    U: np.ndarray,
    m_vec: np.ndarray,
    prev_V: np.ndarray,
) -> np.ndarray:
    """
    Công thức (3) cho FCM và Công thức (7) cho MC-FCM (vector hóa bằng nhân ma trận):
        V_k = sum_i U(i, k)^(m_i) * X_i / sum_i U(i, k)^(m_i)
    """
    U_m = np.power(U, m_vec[:, np.newaxis])
    denom = np.sum(U_m, axis=0)
    V = prev_V.copy()
    valid = denom > 1e-15
    if np.any(valid):
        V[valid] = (U_m[:, valid].T @ X) / denom[valid, np.newaxis]
    return V


def _compute_objective(U: np.ndarray, D: np.ndarray, m_vec: np.ndarray) -> float:
    """
    Công thức (1) cho FCM và Công thức (5) cho MC-FCM:
        J(U, V) = sum_i sum_k U(i, k)^(m_i) * D(i, k)^2
    """
    U_m = np.power(U, m_vec[:, np.newaxis])
    return float(np.sum(U_m * (D ** 2)))


def _validate_solver_args(
    X: np.ndarray,
    n_clusters: int,
    epsilon: float,
    max_iter: int,
    init_centroids: Optional[np.ndarray],
) -> Tuple[np.ndarray, int, float, int]:
    arr = _validate_data_matrix(X)
    n_samples, n_features = arr.shape
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2 or n_clusters > n_samples:
        raise ValueError(f"n_clusters must be an integer between 2 and {n_samples}.")
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon must be finite and strictly greater than 0.")
    m_iter = int(max_iter)
    if m_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if init_centroids is not None:
        ic = np.asarray(init_centroids, dtype=float)
        if ic.shape != (int(n_clusters), n_features):
            raise ValueError(
                f"init_centroids must have shape ({int(n_clusters)}, {n_features}), got {ic.shape}."
            )
        if not np.all(np.isfinite(ic)):
            raise ValueError("init_centroids must contain only finite values.")
    return arr, int(n_clusters), eps, m_iter


def run_fuzzy_cmeans(
    X: np.ndarray,
    n_clusters: int,
    m_vec: np.ndarray,
    epsilon: float = 1e-5,
    max_iter: int = 500,
    init_centroids: Optional[np.ndarray] = None,
    init_method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Bộ giải thống nhất cho cả FCM (m_vec hằng) và MC-FCM (m_vec theo từng phần tử)."""
    arr, c_count, eps, m_iter = _validate_solver_args(
        X, n_clusters, epsilon, max_iter, init_centroids
    )
    m_arr = np.asarray(m_vec, dtype=float)
    if m_arr.ndim != 1 or m_arr.shape[0] != arr.shape[0]:
        raise ValueError(f"m_vec must be a 1D array of length {arr.shape[0]}.")
    if not np.all(np.isfinite(m_arr)) or np.any(m_arr <= 1.0):
        raise ValueError("All fuzzification coefficients m_i must be finite and > 1.0.")

    V = (
        np.asarray(init_centroids, dtype=float).copy()
        if init_centroids is not None
        else initialize_centroids(arr, c_count, method=init_method, seed=seed)
    )
    initial_V = V.copy()

    history_j: List[float] = []
    history_shift: List[float] = []
    converged = False
    U = np.zeros((arr.shape[0], c_count), dtype=float)
    D = np.zeros((arr.shape[0], c_count), dtype=float)

    for _ in range(1, m_iter + 1):
        U, D = _update_membership(arr, V, m_arr)
        history_j.append(_compute_objective(U, D, m_arr))

        V_next = _update_centroids(arr, U, m_arr, V)
        shift = float(np.linalg.norm(V_next - V))
        history_shift.append(shift)
        V = V_next

        if shift < eps:
            converged = True
            U, D = _update_membership(arr, V, m_arr)
            break

    # Đảm bảo final_objective khớp chính xác với (U, V) cuối cùng được trả về
    final_obj = _compute_objective(U, D, m_arr)

    return {
        "centroids": V,
        "initial_centroids": initial_V,
        "membership": U,
        "labels": np.argmax(U, axis=1),
        "m_values": m_arr,
        "iterations": len(history_j),
        "converged": converged,
        "objective_history": history_j,
        "shift_history": history_shift,
        "final_objective": final_obj,
    }


def run_fcm(
    X: np.ndarray,
    n_clusters: int,
    m: float = 2.0,
    epsilon: float = 1e-5,
    max_iter: int = 500,
    init_centroids: Optional[np.ndarray] = None,
    init_method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Chạy FCM chuẩn với 1 hệ số mờ hóa cố định m."""
    arr = _validate_data_matrix(X)
    m_val = float(m)
    if not np.isfinite(m_val) or m_val <= 1.0:
        raise ValueError("Fuzzification coefficient m must be finite and > 1.0.")

    m_vec = np.full(arr.shape[0], m_val, dtype=float)
    result = run_fuzzy_cmeans(
        X=arr,
        n_clusters=n_clusters,
        m_vec=m_vec,
        epsilon=epsilon,
        max_iter=max_iter,
        init_centroids=init_centroids,
        init_method=init_method,
        seed=seed,
    )
    result["algorithm"] = "FCM"
    result["delta_star"] = None
    return result


def run_mcfcm(
    X: np.ndarray,
    n_clusters: int,
    m_L: float = 1.5,
    m_U: float = 4.0,
    alpha: float = 1.0,
    custom_m: Optional[List[float]] = None,
    epsilon: float = 1e-5,
    max_iter: int = 500,
    init_centroids: Optional[np.ndarray] = None,
    init_method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Chạy MC-FCM với hệ số mờ hóa riêng m_i cho từng phần tử."""
    arr = _validate_data_matrix(X)
    if custom_m is not None:
        m_vec = np.asarray(custom_m, dtype=float)
        if m_vec.ndim != 1 or m_vec.shape[0] != arr.shape[0]:
            raise ValueError("custom_m length must match number of samples.")
        if not np.all(np.isfinite(m_vec)) or np.any(m_vec <= 1.0):
            raise ValueError("All custom_m values must be finite and > 1.0.")
        _, delta_star = compute_fuzzification_coefficients(arr, n_clusters, m_L, m_U, alpha)
    else:
        m_vec, delta_star = compute_fuzzification_coefficients(arr, n_clusters, m_L, m_U, alpha)

    result = run_fuzzy_cmeans(
        X=arr,
        n_clusters=n_clusters,
        m_vec=m_vec,
        epsilon=epsilon,
        max_iter=max_iter,
        init_centroids=init_centroids,
        init_method=init_method,
        seed=seed,
    )
    result["algorithm"] = "MC-FCM"
    result["delta_star"] = delta_star
    return result


def _karnik_mendel_1d(
    x_sorted: np.ndarray,
    w_low_sorted: np.ndarray,
    w_high_sorted: np.ndarray,
    fallback: float,
    max_km_iter: int = 50,
) -> Tuple[float, float]:
    """
    Thuật toán giảm kiểu Karnik–Mendel (KM) tìm khoảng tâm cụm [v_L, v_R]
    cho một chiều thuộc tính và một cụm khi trọng số w_i in [w_low, w_high].
    Sử dụng tổng tiền tố (cumulative sum) để mỗi vòng lặp KM chỉ mất O(N).
    """
    n = x_sorted.shape[0]
    total_high = float(np.sum(w_high_sorted))
    if total_high <= 1e-15:
        return fallback, fallback

    if np.allclose(w_low_sorted, w_high_sorted, rtol=1e-12, atol=1e-15):
        total_low = float(np.sum(w_low_sorted))
        if total_low <= 1e-15:
            return fallback, fallback
        exact = float(np.dot(w_low_sorted, x_sorted) / total_low)
        return exact, exact

    w_mid = 0.5 * (w_low_sorted + w_high_sorted)
    denom_mid = float(np.sum(w_mid))
    if denom_mid <= 1e-15:
        return fallback, fallback
    y_init = float(np.dot(w_mid, x_sorted) / denom_mid)

    if n == 1:
        val = float(x_sorted[0])
        return val, val

    # Tổng tiền tố / hậu tố tính 1 lần
    prefix_high_w = np.cumsum(w_high_sorted)
    prefix_high_wx = np.cumsum(w_high_sorted * x_sorted)
    total_high_w = prefix_high_w[-1]
    total_high_wx = prefix_high_wx[-1]

    prefix_low_w = np.cumsum(w_low_sorted)
    prefix_low_wx = np.cumsum(w_low_sorted * x_sorted)
    total_low_w = prefix_low_w[-1]
    total_low_wx = prefix_low_wx[-1]

    def _solve_bound(find_left: bool) -> float:
        y = y_init
        prev_idx = -1
        for _ in range(max_km_iter):
            # Tìm điểm chuyển k sao cho x[k] <= y < x[k+1]
            idx = int(np.searchsorted(x_sorted, y, side="right")) - 1
            idx = max(0, min(n - 2, idx))
            if find_left:
                # Bên trái (<= idx): w_high, bên phải (> idx): w_low
                w_sum = float(prefix_high_w[idx] + (total_low_w - prefix_low_w[idx]))
                wx_sum = float(prefix_high_wx[idx] + (total_low_wx - prefix_low_wx[idx]))
            else:
                # Bên trái (<= idx): w_low, bên phải (> idx): w_high
                w_sum = float(prefix_low_w[idx] + (total_high_w - prefix_high_w[idx]))
                wx_sum = float(prefix_low_wx[idx] + (total_high_wx - prefix_high_wx[idx]))
            if w_sum <= 1e-15:
                return fallback
            y_new = wx_sum / w_sum
            if idx == prev_idx or abs(y_new - y) <= 1e-12:
                return y_new
            prev_idx = idx
            y = y_new
        return y

    return _solve_bound(find_left=True), _solve_bound(find_left=False)


def run_fcmt2i(
    X: np.ndarray,
    n_clusters: int,
    m_L: float = 1.5,
    m_U: float = 4.0,
    epsilon: float = 1e-5,
    max_iter: int = 500,
    init_centroids: Optional[np.ndarray] = None,
    init_method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Cài đặt thuật toán Interval Type-2 Fuzzy C-Means (FCMT2I — Hwang & Rhee, 2007),
    thuật toán nền đối chứng trong Bảng 2–6 bài báo Khang et al. (2020):

    1. Với mỗi vòng lặp, tính hai ma trận độ thuộc U_1 (m = m_L) và U_2 (m = m_U)
       để tạo khoảng mờ loại 2: U_lower = min(U_1, U_2), U_upper = max(U_1, U_2).
    2. Nâng lũy thừa theo m_mid = (m_L + m_U) / 2 để tạo khoảng trọng số
       [U_lower^m_mid, U_upper^m_mid] (khi m_L == m_U tự động suy biến đúng về FCM chuẩn).
    3. Dùng thuật toán giảm kiểu Karnik–Mendel (KM) tìm [v_L, v_R] theo từng cụm & chiều,
       sau đó giải mờ tâm cụm: V_k = (v_L + v_R) / 2.
    4. Độ thuộc đầu ra U = chuẩn hóa hàng của (U_lower + U_upper) / 2 để tổng mỗi hàng = 1.
    """
    arr, c_count, eps, m_iter = _validate_solver_args(
        X, n_clusters, epsilon, max_iter, init_centroids
    )
    m_L = float(m_L)
    m_U = float(m_U)
    if not np.isfinite(m_L) or m_L <= 1.0:
        raise ValueError("m_L must be finite and strictly greater than 1.0.")
    if not np.isfinite(m_U) or m_U < m_L:
        raise ValueError("m_U must be finite and greater than or equal to m_L.")

    n_samples, n_features = arr.shape
    m_mid = 0.5 * (m_L + m_U)
    m_low_vec = np.full(n_samples, m_L, dtype=float)
    m_high_vec = np.full(n_samples, m_U, dtype=float)
    m_mid_vec = np.full(n_samples, m_mid, dtype=float)

    V = (
        np.asarray(init_centroids, dtype=float).copy()
        if init_centroids is not None
        else initialize_centroids(arr, c_count, method=init_method, seed=seed)
    )
    initial_V = V.copy()

    # Tiền xử lý sắp xếp mỗi chiều một lần duy nhất cho thuật toán Karnik–Mendel
    sort_orders = [np.argsort(arr[:, f], kind="mergesort") for f in range(n_features)]
    x_sorted_cols = [arr[sort_orders[f], f] for f in range(n_features)]

    history_j: List[float] = []
    history_shift: List[float] = []
    converged = False
    U = np.zeros((n_samples, c_count), dtype=float)
    D = np.zeros((n_samples, c_count), dtype=float)

    def _compute_type2_membership(cur_V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u1, d_mat = _update_membership(arr, cur_V, m_low_vec)
        if np.isclose(m_U, m_L, rtol=1e-12, atol=1e-15):
            return u1, u1, u1, d_mat
        u2, _ = _update_membership(arr, cur_V, m_high_vec)
        u_lower = np.minimum(u1, u2)
        u_upper = np.maximum(u1, u2)
        u_defuzz = 0.5 * (u_lower + u_upper)
        row_sums = np.sum(u_defuzz, axis=1, keepdims=True)
        u_defuzz = np.where(row_sums > 1e-15, u_defuzz / np.where(row_sums > 1e-15, row_sums, 1.0), 1.0 / c_count)
        return u_lower, u_upper, u_defuzz, d_mat

    for _ in range(1, m_iter + 1):
        u_lower, u_upper, U, D = _compute_type2_membership(V)
        history_j.append(_compute_objective(U, D, m_mid_vec))

        w_lower = np.power(u_lower, m_mid)
        w_upper = np.power(u_upper, m_mid)
        V_next = np.empty_like(V)
        for k in range(c_count):
            for f in range(n_features):
                order = sort_orders[f]
                v_l, v_r = _karnik_mendel_1d(
                    x_sorted_cols[f],
                    w_lower[order, k],
                    w_upper[order, k],
                    fallback=float(V[k, f]),
                )
                V_next[k, f] = 0.5 * (v_l + v_r)

        shift = float(np.linalg.norm(V_next - V))
        history_shift.append(shift)
        V = V_next

        if shift < eps:
            converged = True
            _, _, U, D = _compute_type2_membership(V)
            break

    final_obj = _compute_objective(U, D, m_mid_vec)

    return {
        "algorithm": "FCMT2I",
        "centroids": V,
        "initial_centroids": initial_V,
        "membership": U,
        "labels": np.argmax(U, axis=1),
        "m_values": m_mid_vec,
        "delta_star": None,
        "iterations": len(history_j),
        "converged": converged,
        "objective_history": history_j,
        "shift_history": history_shift,
        "final_objective": final_obj,
    }


def run_multistart(
    X: np.ndarray,
    n_clusters: int,
    algorithm: str = "mcfcm",
    n_runs: int = 10,
    base_seed: int = 42,
    init_method: str = "kmeans++",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Chạy thuật toán nhiều lần với các tâm khởi tạo khác nhau và chọn lần có
    hàm mục tiêu cuối cùng J(U, V) nhỏ nhất (theo khuyến nghị trong Mục 4
    Khang et al. 2020 và Vendramin et al. 2010 để giảm phụ thuộc khởi tạo).
    """
    algo = algorithm.lower().strip()
    if algo not in ("fcm", "mcfcm", "fcmt2i"):
        raise ValueError(f"Unknown algorithm '{algorithm}'. Expected 'fcm', 'mcfcm', or 'fcmt2i'.")
    if not isinstance(n_runs, (int, np.integer)) or n_runs < 1:
        raise ValueError("n_runs must be an integer >= 1.")

    runner_map = {
        "fcm": run_fcm,
        "mcfcm": run_mcfcm,
        "fcmt2i": run_fcmt2i,
    }
    runner = runner_map[algo]

    best_result: Optional[Dict[str, Any]] = None
    for i in range(int(n_runs)):
        res = runner(
            X=X,
            n_clusters=n_clusters,
            init_method=init_method,
            seed=int(base_seed) + i,
            **kwargs,
        )
        if best_result is None or res["final_objective"] < best_result["final_objective"]:
            best_result = res

    assert best_result is not None
    return best_result
