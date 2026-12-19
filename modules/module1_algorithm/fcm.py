"""
Module 1 — Phần 2: Cài đặt thuật toán FCM chuẩn (Mục 2.1) và MC-FCM (Mục 3.2).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .fuzzification import compute_fuzzification_coefficients


def initialize_centroids(
    X: np.ndarray,
    n_clusters: int,
    method: str = "kmeans++",
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Khởi tạo C tâm cụm ban đầu V^(0)."""
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    if n_clusters > n_samples:
        raise ValueError("Number of clusters C cannot exceed number of samples N.")

    if method == "random_samples":
        indices = rng.choice(n_samples, size=n_clusters, replace=False)
        return X[indices].copy()

    if method == "random_uniform":
        mins = np.min(X, axis=0)
        maxs = np.max(X, axis=0)
        return rng.uniform(mins, maxs, size=(n_clusters, X.shape[1]))

    # Mặc định: k-means++ để hội tụ ổn định
    centroids = np.empty((n_clusters, X.shape[1]), dtype=float)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = X[first_idx]

    for c in range(1, n_clusters):
        dists_sq = np.min(
            np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :c, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists_sq))
        if total <= 0.0:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = dists_sq / total
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = X[next_idx]
    return centroids


def _update_membership(
    X: np.ndarray,
    V: np.ndarray,
    m_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Công thức (2) cho FCM và Công thức (10) cho MC-FCM:
    U(i, k) = [ sum_{j=1}^C (D(i, k) / D(i, j))^(2 / (m_i - 1)) ]^(-1)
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
            U[i, z_cols] = 1.0 / np.sum(z_cols)

    non_zero_rows = np.where(~has_zero)[0]
    if len(non_zero_rows) > 0:
        D_nz = D[non_zero_rows]
        exponents = (2.0 / (m_vec[non_zero_rows] - 1.0))[:, np.newaxis]
        log_weights = -exponents * np.log(D_nz)
        max_log = np.max(log_weights, axis=1, keepdims=True)
        weights = np.exp(log_weights - max_log)
        U[non_zero_rows] = weights / np.sum(weights, axis=1, keepdims=True)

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
    """
    U_m = np.power(U, m_vec[:, np.newaxis])
    denom = np.sum(U_m, axis=0)
    V = np.empty_like(prev_V)
    for k in range(prev_V.shape[0]):
        if denom[k] <= 1e-15:
            V[k] = prev_V[k]
        else:
            V[k] = np.sum(U_m[:, k : k + 1] * X, axis=0) / denom[k]
    return V


def _compute_objective(U: np.ndarray, D: np.ndarray, m_vec: np.ndarray) -> float:
    """
    Công thức (1) cho FCM và Công thức (5) cho MC-FCM:
    J(U, V) = sum_i sum_k U(i, k)^(m_i) * D(i, k)^2
    """
    U_m = np.power(U, m_vec[:, np.newaxis])
    return float(np.sum(U_m * (D ** 2)))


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
    X = np.asarray(X, dtype=float)
    m_vec = np.asarray(m_vec, dtype=float)

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("Dataset X must be a 2D array with at least 2 samples.")
    if n_clusters < 2 or n_clusters > X.shape[0]:
        raise ValueError(f"n_clusters must be between 2 and {X.shape[0]}.")
    if np.any(m_vec <= 1.0):
        raise ValueError("All fuzzification coefficients m_i must be > 1.0.")

    V = (
        init_centroids.copy()
        if init_centroids is not None
        else initialize_centroids(X, n_clusters, method=init_method, seed=seed)
    )
    initial_V = V.copy()

    history_j: List[float] = []
    history_shift: List[float] = []
    converged = False
    U = np.zeros((X.shape[0], n_clusters), dtype=float)
    D = np.zeros((X.shape[0], n_clusters), dtype=float)

    for _ in range(1, max_iter + 1):
        U, D = _update_membership(X, V, m_vec)
        history_j.append(_compute_objective(U, D, m_vec))

        V_next = _update_centroids(X, U, m_vec, V)
        shift = float(np.linalg.norm(V_next - V))
        history_shift.append(shift)
        V = V_next

        if shift < epsilon:
            converged = True
            U, D = _update_membership(X, V, m_vec)
            break

    return {
        "centroids": V,
        "initial_centroids": initial_V,
        "membership": U,
        "labels": np.argmax(U, axis=1),
        "m_values": m_vec,
        "iterations": len(history_j),
        "converged": converged,
        "objective_history": history_j,
        "shift_history": history_shift,
        "final_objective": history_j[-1] if history_j else 0.0,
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
    m_vec = np.full(X.shape[0], float(m), dtype=float)
    result = run_fuzzy_cmeans(
        X=X,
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
    if custom_m is not None:
        m_vec = np.asarray(custom_m, dtype=float)
        if m_vec.shape[0] != X.shape[0]:
            raise ValueError("custom_m length must match number of samples.")
        _, delta_star = compute_fuzzification_coefficients(X, n_clusters, m_L, m_U, alpha)
    else:
        m_vec, delta_star = compute_fuzzification_coefficients(X, n_clusters, m_L, m_U, alpha)

    result = run_fuzzy_cmeans(
        X=X,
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
