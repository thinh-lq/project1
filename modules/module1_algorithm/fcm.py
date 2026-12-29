"""
Module 1 — Phần 2: Cài đặt thuật toán FCM chuẩn (Mục 2.1), MC-FCM (Mục 3.2),
FCMT2I (Hwang & Rhee 2007, dùng để so sánh trong Bảng 2–6 bài báo Khang et al., 2020),
và bộ chạy đa khởi tạo (multi-start) theo khuyến nghị của cả hai bài báo.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .fuzzification import (
    _coerce_real_2d_array,
    _is_strict_int,
    _safe_euclidean_distances,
    _validate_data_matrix,
    compute_fuzzification_coefficients,
)

_VALID_INIT_METHODS = ("kmeans++", "random_samples", "random_uniform")
_MULTISTART_ALLOWED_KWARGS = {
    "fcm": {"m", "epsilon", "max_iter", "init_centroids"},
    "mcfcm": {"m_L", "m_U", "alpha", "custom_m", "epsilon", "max_iter", "init_centroids"},
    "fcmt2i": {"m_L", "m_U", "epsilon", "max_iter", "init_centroids"},
}


def _coerce_real_1d_array(values: Any, name: str, expected_len: int) -> np.ndarray:
    """Chuyển đổi và kiểm tra vector số thực 1D hữu hạn có độ dài chính xác."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to a numeric array.") from exc
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain only real numeric values, not complex numbers.")
    try:
        arr = np.array(raw, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only finite real numeric values.") from exc
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must be a 1D array of length {expected_len}.")
    return arr


def _compute_scale_frame(
    X: np.ndarray,
    init_V: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray, Optional[np.ndarray]]:
    """
    Dịch chuyển tâm midpoint và chuẩn hóa scale dữ liệu về [-1, 1] để thuật toán
    bất biến theo quy mô (loại bỏ overflow/underflow, ngưỡng zero_mask và epsilon
    phụ thuộc tuyệt đối vào scale).
    """
    data_min = np.min(X, axis=0)
    data_max = np.max(X, axis=0)
    with np.errstate(over="ignore"):
        span = data_max - data_min
        origin = np.where(np.isfinite(span), data_min + 0.5 * span, 0.5 * data_min + 0.5 * data_max)
    shifted = X - origin
    max_abs = float(np.max(np.abs(shifted)))
    scale = max_abs if max_abs > 0.0 else 1.0
    X_scaled = shifted / scale

    V_scaled: Optional[np.ndarray] = None
    if init_V is not None:
        with np.errstate(over="ignore"):
            v_try = (init_V - origin) / scale
        if np.all(np.isfinite(v_try)):
            V_scaled = v_try
        else:
            # Fallback khi init_centroids ở cực xa so với X: dùng scale chung không dịch
            combined_scale = max(float(np.max(np.abs(X))), float(np.max(np.abs(init_V))))
            scale = combined_scale if combined_scale > 0.0 else 1.0
            origin = np.zeros(X.shape[1], dtype=float)
            X_scaled = X / scale
            V_scaled = init_V / scale
    return origin, scale, X_scaled, V_scaled


def initialize_centroids(
    X: np.ndarray,
    n_clusters: int,
    method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Khởi tạo C tâm cụm ban đầu V^(0)."""
    arr = _validate_data_matrix(X)
    n_samples, n_features = arr.shape
    if not _is_strict_int(n_clusters) or int(n_clusters) < 1 or int(n_clusters) > n_samples:
        raise ValueError(f"n_clusters must be an integer between 1 and {n_samples}.")
    if method not in _VALID_INIT_METHODS:
        raise ValueError(f"Unknown init method '{method}'. Expected one of {_VALID_INIT_METHODS}.")

    n_clusters = int(n_clusters)
    rng = np.random.default_rng(seed)

    if method == "random_samples":
        unique_rows = np.unique(arr, axis=0)
        if unique_rows.shape[0] >= n_clusters:
            indices = rng.choice(unique_rows.shape[0], size=n_clusters, replace=False)
            return unique_rows[indices].copy()
        indices = rng.choice(n_samples, size=n_clusters, replace=False)
        return arr[indices].copy()

    if method == "random_uniform":
        mins = np.min(arr, axis=0)
        maxs = np.max(arr, axis=0)
        with np.errstate(over="ignore"):
            span = maxs - mins
        if np.all(np.isfinite(span)):
            return rng.uniform(mins, maxs, size=(n_clusters, n_features))
        # Tránh overflow của rng.uniform khi max - min > fmax (vd. [-1e308, 1e308])
        half_mins = 0.5 * mins
        half_maxs = 0.5 * maxs
        return 2.0 * rng.uniform(half_mins, half_maxs, size=(n_clusters, n_features))

    # Mặc định: k-means++ dùng khoảng cách an toàn theo max-norm (không overflow/underflow)
    centroids = np.empty((n_clusters, n_features), dtype=float)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = arr[first_idx]

    for c in range(1, n_clusters):
        d_mat = _safe_euclidean_distances(arr, centroids[:c])
        min_d = np.min(d_mat, axis=1)
        finite_d = min_d[np.isfinite(min_d)]
        if np.any(np.isinf(min_d)):
            inf_mask = np.isinf(min_d)
            probs = inf_mask.astype(float) / float(np.sum(inf_mask))
            next_idx = int(rng.choice(n_samples, p=probs))
        else:
            max_d = float(np.max(finite_d)) if finite_d.size > 0 else 0.0
            if max_d <= 0.0:
                next_idx = int(rng.integers(0, n_samples))
            else:
                ratios = min_d / max_d
                weights = ratios * ratios
                total = float(np.sum(weights))
                if total <= 0.0 or not np.isfinite(total):
                    next_idx = int(rng.integers(0, n_samples))
                else:
                    probs = weights / total
                    next_idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = arr[next_idx]
    return centroids


def _update_membership(
    X: np.ndarray,
    V: np.ndarray,
    m_vec: np.ndarray,
    zero_tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Công thức (2) cho FCM và Công thức (10) cho MC-FCM:
        U(i, k) = [ sum_{j=1}^C (D(i, k) / D(i, j))^(2 / (m_i - 1)) ]^(-1)

    Dùng khoảng cách an toàn theo block và tỷ số chuẩn hóa log(D(i, k) / min_j D(i, j)) >= 0
    để tuyệt đối tránh tràn số / NaN khi m_i tiến sát 1^+ hoặc khoảng cách chênh lệch lớn.
    """
    D = _safe_euclidean_distances(X, V)
    n_samples, n_clusters = D.shape
    U = np.zeros((n_samples, n_clusters), dtype=float)

    zero_mask = D <= zero_tol
    has_zero = np.any(zero_mask, axis=1)

    if np.any(has_zero):
        for i in np.where(has_zero)[0]:
            z_cols = zero_mask[i]
            U[i, z_cols] = 1.0 / float(np.sum(z_cols))

    non_zero_rows = np.where(~has_zero)[0]
    if len(non_zero_rows) > 0:
        D_nz = D[non_zero_rows]
        min_D = np.min(D_nz, axis=1, keepdims=True)
        finite_min = np.isfinite(min_D[:, 0])

        if np.any(~finite_min):
            bad_rows = non_zero_rows[~finite_min]
            U[bad_rows] = 1.0 / float(n_clusters)

        if np.any(finite_min):
            good_rows = non_zero_rows[finite_min]
            D_good = D_nz[finite_min]
            min_D_good = min_D[finite_min]
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                log_ratio = np.log(D_good / min_D_good)  # >= 0; bằng 0 tại tâm gần nhất
                exponents = (2.0 / (m_vec[good_rows] - 1.0))[:, np.newaxis]
                # Tránh 0.0 * inf = NaN trong IEEE-754 khi m_i cực sát 1^+
                log_weights = np.where(log_ratio == 0.0, 0.0, -exponents * log_ratio)
                weights = np.exp(log_weights)
            U[good_rows] = weights / np.sum(weights, axis=1, keepdims=True)

    return U, D


def _update_centroids(
    X: np.ndarray,
    U: np.ndarray,
    m_vec: np.ndarray,
    prev_V: np.ndarray,
) -> np.ndarray:
    """
    Công thức (3) cho FCM và Công thức (7) cho MC-FCM:
        V_k = sum_i U(i, k)^(m_i) * X_i / sum_i U(i, k)^(m_i)

    Chuẩn hóa trọng số trước khi nhân với X để tránh tràn số, và dùng log-sum-exp
    theo từng cụm khi U^m underflow (vd. m hoặc m_U rất lớn như 50–500).
    """
    if not np.all(np.isfinite(U)):
        raise ValueError("Membership matrix U contains non-finite values.")

    with np.errstate(under="ignore"):
        U_m = np.power(U, m_vec[:, np.newaxis])
    denom = np.sum(U_m, axis=0)
    V = prev_V.copy()

    normal_mask = np.isfinite(denom) & (denom > 1e-15)
    if np.any(normal_mask):
        weights = U_m[:, normal_mask] / denom[np.newaxis, normal_mask]
        V[normal_mask] = weights.T @ X

    # Fallback log-sum-exp cho các cụm bị underflow khi m_i lớn
    underflow_cols = np.where(~normal_mask)[0]
    for k in underflow_cols:
        pos_idx = np.where(U[:, k] > 0.0)[0]
        if pos_idx.size == 0:
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_w = m_vec[pos_idx] * np.log(U[pos_idx, k])
        max_log_w = float(np.max(log_w))
        if not np.isfinite(max_log_w):
            continue
        w = np.exp(log_w - max_log_w)
        w_sum = float(np.sum(w))
        if w_sum > 0.0 and np.isfinite(w_sum):
            V[k] = (w / w_sum) @ X[pos_idx]
    return V


def _compute_objective(U: np.ndarray, D: np.ndarray, m_vec: np.ndarray) -> float:
    """
    Công thức (1) cho FCM và Công thức (5) cho MC-FCM:
        J(U, V) = sum_i sum_k U(i, k)^(m_i) * D(i, k)^2
    Tránh sinh NaN từ 0.0 * inf khi khoảng cách cực lớn.
    """
    with np.errstate(under="ignore"):
        U_m = np.power(U, m_vec[:, np.newaxis])
    with np.errstate(over="ignore", invalid="ignore"):
        d_sq = D * D
        terms = np.where(U_m == 0.0, 0.0, U_m * d_sq)
        return float(np.sum(terms))


def _validate_solver_args(
    X: np.ndarray,
    n_clusters: int,
    epsilon: float,
    max_iter: int,
    init_centroids: Optional[np.ndarray],
) -> Tuple[np.ndarray, int, float, int, Optional[np.ndarray]]:
    arr = _validate_data_matrix(X)
    n_samples, n_features = arr.shape
    if not _is_strict_int(n_clusters) or int(n_clusters) < 2 or int(n_clusters) > n_samples:
        raise ValueError(f"n_clusters must be an integer between 2 and {n_samples}.")
    try:
        eps = float(epsilon)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("epsilon must be a finite real number strictly greater than 0.") from exc
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon must be finite and strictly greater than 0.")
    if not _is_strict_int(max_iter) or int(max_iter) < 1:
        raise ValueError("max_iter must be an integer at least 1.")

    ic_arr: Optional[np.ndarray] = None
    if init_centroids is not None:
        ic_arr = _coerce_real_2d_array(init_centroids, name="init_centroids", min_samples=1)
        if ic_arr.shape != (int(n_clusters), n_features):
            raise ValueError(
                f"init_centroids must have shape ({int(n_clusters)}, {n_features}), got {ic_arr.shape}."
            )
    return arr, int(n_clusters), eps, int(max_iter), ic_arr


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
    """
    Bộ giải thống nhất cho cả FCM (m_vec hằng) và MC-FCM (m_vec theo từng phần tử).

    Lưu ý:
    - `epsilon` được đánh giá tương đối trên dữ liệu đã chuẩn hóa scale về [-1, 1]
      (tương đương ||V^(l+1) - V^(l)|| < epsilon * data_scale).
    - `objective_history` ghi J(U^(l), V^(l-1)) ở đầu mỗi vòng lặp (trước khi cập nhật V),
      còn `final_objective` ghi J(U_final, V_final) khớp chính xác với tâm V cuối cùng.
    """
    arr, c_count, eps, m_iter, ic_arr = _validate_solver_args(
        X, n_clusters, epsilon, max_iter, init_centroids
    )
    m_arr = _coerce_real_1d_array(m_vec, name="m_vec", expected_len=arr.shape[0])
    if not np.all(np.isfinite(m_arr)) or np.any(m_arr <= 1.0):
        raise ValueError("All fuzzification coefficients m_i must be finite and > 1.0.")

    origin, scale, X_scaled, ic_scaled = _compute_scale_frame(arr, ic_arr)
    V = (
        ic_scaled.copy()
        if ic_scaled is not None
        else initialize_centroids(X_scaled, c_count, method=init_method, seed=seed)
    )
    initial_V_orig = V * scale + origin

    history_j_scaled: List[float] = []
    history_shift_scaled: List[float] = []
    converged = False
    U = np.zeros((arr.shape[0], c_count), dtype=float)
    D = np.zeros((arr.shape[0], c_count), dtype=float)

    for _ in range(1, m_iter + 1):
        U, D = _update_membership(X_scaled, V, m_arr, zero_tol=1e-12)
        history_j_scaled.append(_compute_objective(U, D, m_arr))

        V_next = _update_centroids(X_scaled, U, m_arr, V)
        shift = float(np.linalg.norm(V_next - V))
        history_shift_scaled.append(shift)
        V = V_next

        if shift < eps:
            converged = True
            break

    # Đảm bảo U, D, labels và final_objective luôn khớp chính xác với tâm V cuối cùng
    # (kể cả khi vòng lặp dừng do chạm ngưỡng max_iter)
    U, D = _update_membership(X_scaled, V, m_arr, zero_tol=1e-12)
    final_obj_scaled = _compute_objective(U, D, m_arr)

    with np.errstate(over="ignore"):
        scale_sq = scale * scale
        history_j = [float(v * scale_sq) for v in history_j_scaled]
        history_shift = [float(s * scale) for s in history_shift_scaled]
        final_obj = float(final_obj_scaled * scale_sq)
        final_V_orig = V * scale + origin

    return {
        "centroids": final_V_orig,
        "initial_centroids": initial_V_orig,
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
    try:
        m_val = float(m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Fuzzification coefficient m must be a finite real number > 1.0.") from exc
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
    """
    Chạy MC-FCM với hệ số mờ hóa riêng m_i cho từng phần tử.
    Khi truyền `custom_m`, thuật toán dùng trực tiếp vector đó (bỏ qua m_L/m_U/alpha
    và không tốn chi phí O(N^2) để tính delta_star; trả về delta_star=None).
    """
    arr = _validate_data_matrix(X)
    if custom_m is not None:
        m_vec = _coerce_real_1d_array(custom_m, name="custom_m", expected_len=arr.shape[0])
        if not np.all(np.isfinite(m_vec)) or np.any(m_vec <= 1.0):
            raise ValueError("All custom_m values must be finite and > 1.0.")
        delta_star: Optional[np.ndarray] = None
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

    Sử dụng tổng tiền tố + hậu tố trực tiếp (không trừ total - prefix để tránh
    triệt tiêu số học), chuẩn hóa trọng số theo max(w_high) để tránh underflow,
    ngưỡng dừng tương đối theo scale dữ liệu và phát hiện chu trình bằng tập hợp.
    """
    n = x_sorted.shape[0]
    w_max = float(np.max(w_high_sorted))
    if not np.isfinite(w_max) or w_max <= 0.0:
        return fallback, fallback

    wl = w_low_sorted / w_max
    wh = w_high_sorted / w_max
    if not (np.all(np.isfinite(wl)) and np.all(np.isfinite(wh))):
        return fallback, fallback

    x_scale = float(np.max(np.abs(x_sorted)))
    if not np.isfinite(x_scale):
        return fallback, fallback
    rel_base = max(x_scale, np.finfo(float).tiny)

    if np.allclose(wl, wh, rtol=1e-12, atol=0.0):
        total_low = float(np.sum(wl))
        if total_low <= 0.0:
            return fallback, fallback
        exact = float(np.dot(wl, x_sorted) / total_low)
        return exact, exact

    w_mid = 0.5 * (wl + wh)
    denom_mid = float(np.sum(w_mid))
    if denom_mid <= 0.0:
        return fallback, fallback
    y_init = float(np.dot(w_mid, x_sorted) / denom_mid)

    if n == 1:
        val = float(x_sorted[0])
        return val, val

    # Tổng tiền tố và hậu tố trực tiếp (không dùng phép trừ total - prefix)
    wh_x = wh * x_sorted
    wl_x = wl * x_sorted
    prefix_high_w = np.cumsum(wh)
    prefix_high_wx = np.cumsum(wh_x)
    suffix_high_w = np.cumsum(wh[::-1])[::-1]
    suffix_high_wx = np.cumsum(wh_x[::-1])[::-1]

    prefix_low_w = np.cumsum(wl)
    prefix_low_wx = np.cumsum(wl_x)
    suffix_low_w = np.cumsum(wl[::-1])[::-1]
    suffix_low_wx = np.cumsum(wl_x[::-1])[::-1]

    def _solve_bound(find_left: bool) -> float:
        y = y_init
        seen_indices = set()
        for _ in range(max_km_iter):
            # Tìm điểm chuyển k sao cho x[k] <= y < x[k+1]
            idx = int(np.searchsorted(x_sorted, y, side="right")) - 1
            idx = max(0, min(n - 2, idx))
            if find_left:
                # Bên trái (<= idx): w_high, bên phải (> idx): w_low
                w_sum = float(prefix_high_w[idx] + suffix_low_w[idx + 1])
                wx_sum = float(prefix_high_wx[idx] + suffix_low_wx[idx + 1])
            else:
                # Bên trái (<= idx): w_low, bên phải (> idx): w_high
                w_sum = float(prefix_low_w[idx] + suffix_high_w[idx + 1])
                wx_sum = float(prefix_low_wx[idx] + suffix_high_wx[idx + 1])
            if w_sum <= 0.0 or not np.isfinite(w_sum) or not np.isfinite(wx_sum):
                return fallback
            y_new = wx_sum / w_sum
            tol = 1e-12 * max(abs(y_new), abs(y), rel_base)
            if idx in seen_indices or abs(y_new - y) <= tol:
                return y_new
            seen_indices.add(idx)
            y = y_new
        return y

    return _solve_bound(find_left=True), _solve_bound(find_left=False)


def _compute_log_weight_bounds(
    u_lower: np.ndarray,
    u_upper: np.ndarray,
    m_mid: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính [u_lower^m_mid, u_upper^m_mid] được chuẩn hóa theo max(u_upper^m_mid)
    trên từng cụm để không bị underflow về 0 khi m_mid lớn (vd. m_U >= 50).
    """
    n_samples, n_clusters = u_upper.shape
    w_lower = np.zeros((n_samples, n_clusters), dtype=float)
    w_upper = np.zeros((n_samples, n_clusters), dtype=float)

    for k in range(n_clusters):
        pos_u = u_upper[:, k] > 0.0
        if not np.any(pos_u):
            continue
        log_wh = m_mid * np.log(u_upper[pos_u, k])
        max_log = float(np.max(log_wh))
        if not np.isfinite(max_log):
            continue
        w_upper[pos_u, k] = np.exp(log_wh - max_log)
        pos_l = u_lower[:, k] > 0.0
        if np.any(pos_l):
            log_wl = m_mid * np.log(u_lower[pos_l, k])
            w_lower[pos_l, k] = np.exp(log_wl - max_log)
    return w_lower, w_upper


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
    Cài đặt biến thể Interval Type-2 Fuzzy C-Means (FCMT2I — dựa trên Hwang & Rhee, 2007),
    thuật toán nền đối chứng trong Bảng 2–6 bài báo Khang et al. (2020):

    1. Với mỗi vòng lặp, tính hai ma trận độ thuộc U_1 (m = m_L) và U_2 (m = m_U)
       để tạo khoảng mờ loại 2: U_lower = min(U_1, U_2), U_upper = max(U_1, U_2).
    2. Nâng lũy thừa theo m_mid = (m_L + m_U) / 2 để tạo khoảng trọng số
       [U_lower^m_mid, U_upper^m_mid] (khi m_L == m_U tự động suy biến đúng về FCM chuẩn).
       Lưu ý: đây là xấp xỉ đơn giản hóa với một số mũ m_mid duy nhất; vì bước cập nhật tâm
       dùng giải mờ Karnik–Mendel nên `objective_history` không được đảm bảo đơn điệu giảm.
    3. Dùng thuật toán giảm kiểu Karnik–Mendel (KM) tìm [v_L, v_R] theo từng cụm & chiều,
       sau đó giải mờ tâm cụm: V_k = (v_L + v_R) / 2.
    4. Độ thuộc đầu ra U = chuẩn hóa hàng của (U_lower + U_upper) / 2 để tổng mỗi hàng = 1.
    """
    arr, c_count, eps, m_iter, ic_arr = _validate_solver_args(
        X, n_clusters, epsilon, max_iter, init_centroids
    )
    try:
        m_L = float(m_L)
        m_U = float(m_U)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("m_L and m_U must be finite real numbers.") from exc
    if not np.isfinite(m_L) or m_L <= 1.0:
        raise ValueError("m_L must be finite and strictly greater than 1.0.")
    if not np.isfinite(m_U) or m_U < m_L:
        raise ValueError("m_U must be finite and greater than or equal to m_L.")

    n_samples, n_features = arr.shape
    m_mid = 0.5 * (m_L + m_U)
    m_low_vec = np.full(n_samples, m_L, dtype=float)
    m_high_vec = np.full(n_samples, m_U, dtype=float)
    m_mid_vec = np.full(n_samples, m_mid, dtype=float)

    origin, scale, X_scaled, ic_scaled = _compute_scale_frame(arr, ic_arr)
    V = (
        ic_scaled.copy()
        if ic_scaled is not None
        else initialize_centroids(X_scaled, c_count, method=init_method, seed=seed)
    )
    initial_V_orig = V * scale + origin

    # Tiền xử lý sắp xếp mỗi chiều một lần duy nhất cho thuật toán Karnik–Mendel
    sort_orders = [np.argsort(X_scaled[:, f], kind="mergesort") for f in range(n_features)]
    x_sorted_cols = [X_scaled[sort_orders[f], f] for f in range(n_features)]

    history_j_scaled: List[float] = []
    history_shift_scaled: List[float] = []
    converged = False
    U = np.zeros((n_samples, c_count), dtype=float)
    D = np.zeros((n_samples, c_count), dtype=float)

    def _compute_type2_membership(cur_V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u1, d_mat = _update_membership(X_scaled, cur_V, m_low_vec, zero_tol=1e-12)
        if m_U <= m_L or (m_U - m_L) <= 1e-12 * max(abs(m_U), abs(m_L)):
            return u1, u1, u1, d_mat
        u2, _ = _update_membership(X_scaled, cur_V, m_high_vec, zero_tol=1e-12)
        u_lower = np.minimum(u1, u2)
        u_upper = np.maximum(u1, u2)
        u_defuzz = 0.5 * (u_lower + u_upper)
        row_sums = np.sum(u_defuzz, axis=1, keepdims=True)
        u_defuzz = np.where(
            row_sums > 0.0,
            u_defuzz / np.where(row_sums > 0.0, row_sums, 1.0),
            1.0 / float(c_count),
        )
        return u_lower, u_upper, u_defuzz, d_mat

    for _ in range(1, m_iter + 1):
        u_lower, u_upper, U, D = _compute_type2_membership(V)
        history_j_scaled.append(_compute_objective(U, D, m_mid_vec))

        w_lower, w_upper = _compute_log_weight_bounds(u_lower, u_upper, m_mid)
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
        history_shift_scaled.append(shift)
        V = V_next

        if shift < eps:
            converged = True
            break

    _, _, U, D = _compute_type2_membership(V)
    final_obj_scaled = _compute_objective(U, D, m_mid_vec)

    with np.errstate(over="ignore"):
        scale_sq = scale * scale
        history_j = [float(v * scale_sq) for v in history_j_scaled]
        history_shift = [float(s * scale) for s in history_shift_scaled]
        final_obj = float(final_obj_scaled * scale_sq)
        final_V_orig = V * scale + origin

    return {
        "algorithm": "FCMT2I",
        "centroids": final_V_orig,
        "initial_centroids": initial_V_orig,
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
    if not isinstance(algorithm, str):
        raise ValueError("algorithm must be a string: 'fcm', 'mcfcm', or 'fcmt2i'.")
    algo = algorithm.lower().strip()
    if algo not in ("fcm", "mcfcm", "fcmt2i"):
        raise ValueError(f"Unknown algorithm '{algorithm}'. Expected 'fcm', 'mcfcm', or 'fcmt2i'.")
    if not _is_strict_int(n_runs) or int(n_runs) < 1:
        raise ValueError("n_runs must be an integer >= 1.")
    if not _is_strict_int(base_seed):
        raise ValueError("base_seed must be an integer.")

    allowed = _MULTISTART_ALLOWED_KWARGS[algo]
    unexpected = set(kwargs.keys()) - allowed
    if unexpected:
        bad = ", ".join(sorted(unexpected))
        raise ValueError(f"Unexpected keyword argument(s) for '{algo}': {bad}.")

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
        obj = res["final_objective"]
        if best_result is None:
            best_result = res
            continue
        best_obj = best_result["final_objective"]
        if np.isfinite(obj) and (not np.isfinite(best_obj) or obj < best_obj):
            best_result = res

    assert best_result is not None
    return best_result
