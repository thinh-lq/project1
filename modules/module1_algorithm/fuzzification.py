"""
Module 1 — Phần 1: Tính mật độ lân cận delta_i* và hệ số mờ hóa riêng m_i
(Mục 3.1, Công thức 4 trong bài báo Khang et al., Algorithms 2020).
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


def _validate_data_matrix(X: np.ndarray) -> np.ndarray:
    """Chuyển đổi và kiểm tra ma trận dữ liệu X (2D, hữu hạn, >= 2 mẫu, >= 1 chiều)."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("Dataset X must be a 2D array with at least 2 samples and 1 feature.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dataset X must contain only finite numeric values.")
    return arr


def compute_pairwise_distances(X: np.ndarray) -> np.ndarray:
    """
    Tính ma trận khoảng cách Euclid delta_ij = ||X_i - X_j|| bằng khai triển đại số:
        ||X_i - X_j||^2 = ||X_i||^2 + ||X_j||^2 - 2 X_i · X_j
    Sau khi dịch tâm về gốc (bảo toàn khoảng cách và giảm sai số triệt tiêu số học),
    bộ nhớ giảm từ O(N^2 * d) xuống O(N^2) và tận dụng phép nhân ma trận BLAS.
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("Dataset X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dataset X must contain only finite numeric values.")

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    sq_norms = np.einsum("ij,ij->i", centered, centered)
    dist_sq = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2.0 * (centered @ centered.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    np.fill_diagonal(dist_sq, 0.0)
    return np.sqrt(dist_sq)


def compute_fuzzification_coefficients(
    X: np.ndarray,
    n_clusters: int,
    m_L: float = 1.5,
    m_U: float = 4.0,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính hệ số mờ hóa m_i cho từng phần tử X_i theo Mục 3.1 bài báo:
    1. Tính khoảng cách cặp delta_ij = ||X_i - X_j||.
    2. Lấy tổng khoảng cách tới k = floor(N/C) láng giềng gần nhất -> delta_i*.
       Dùng `np.partition` để đạt đúng độ phức tạp O(N^2) như bài báo nêu
       (thay vì O(N^2 log N) khi sắp xếp toàn bộ hàng).
       Lưu ý trường hợp biên: k được kẹp tối thiểu bằng 2 để tránh chỉ cộng chính
       khoảng cách delta_ii = 0 khi N/C < 2.
    3. Ánh xạ (Công thức 4):
       m_i = m_L + (m_U - m_L) * ((delta_i* - delta_min) / (delta_max - delta_min))^alpha.
    """
    arr = _validate_data_matrix(X)
    n_samples = arr.shape[0]
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2 or n_clusters > n_samples:
        raise ValueError(f"n_clusters must be an integer between 2 and {n_samples}.")

    m_L = float(m_L)
    m_U = float(m_U)
    alpha = float(alpha)
    if not np.isfinite(m_L) or m_L <= 1.0:
        raise ValueError("m_L must be finite and strictly greater than 1.0.")
    if not np.isfinite(m_U) or m_U < m_L:
        raise ValueError("m_U must be finite and greater than or equal to m_L.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and strictly greater than 0.")

    dist_matrix = compute_pairwise_distances(arr)
    k_neighbors = max(2, min(n_samples, int(n_samples // int(n_clusters))))
    if k_neighbors < n_samples:
        nearest = np.partition(dist_matrix, k_neighbors - 1, axis=1)[:, :k_neighbors]
    else:
        nearest = dist_matrix
    delta_star = np.sum(nearest, axis=1)

    delta_min = float(np.min(delta_star))
    delta_max = float(np.max(delta_star))

    if np.isclose(delta_max, delta_min, rtol=1e-12, atol=1e-15):
        m_values = np.full(n_samples, m_L, dtype=float)
    else:
        normalized = np.clip((delta_star - delta_min) / (delta_max - delta_min), 0.0, 1.0)
        m_values = m_L + (m_U - m_L) * np.power(normalized, alpha)

    return m_values, delta_star
