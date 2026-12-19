"""
Module 1 — Phần 1: Tính mật độ lân cận delta_i* và hệ số mờ hóa riêng m_i
(Mục 3.1, Công thức 4 trong bài báo Khang et al., Algorithms 2020).
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


def compute_pairwise_distances(X: np.ndarray) -> np.ndarray:
    """Tính ma trận khoảng cách Euclid delta_ij = ||X_i - X_j||."""
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=2)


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
    2. Sắp xếp tăng dần theo j, lấy tổng khoảng cách tới floor(N/C) láng giềng gần nhất -> delta_i*.
    3. Ánh xạ: m_i = m_L + (m_U - m_L) * ((delta_i* - delta_min) / (delta_max - delta_min))^alpha.
    """
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    if m_L <= 1.0:
        raise ValueError("m_L must be strictly greater than 1.0")
    if m_U < m_L:
        raise ValueError("m_U must be greater than or equal to m_L")
    if alpha <= 0.0:
        raise ValueError("alpha must be strictly greater than 0")

    dist_matrix = compute_pairwise_distances(X)
    sorted_dists = np.sort(dist_matrix, axis=1)

    k_neighbors = max(2, min(n_samples, int(n_samples // n_clusters)))
    delta_star = np.sum(sorted_dists[:, :k_neighbors], axis=1)

    delta_min = float(np.min(delta_star))
    delta_max = float(np.max(delta_star))

    if np.isclose(delta_max, delta_min):
        m_values = np.full(n_samples, float(m_L), dtype=float)
    else:
        normalized = np.clip((delta_star - delta_min) / (delta_max - delta_min), 0.0, 1.0)
        m_values = m_L + (m_U - m_L) * np.power(normalized, alpha)

    return m_values, delta_star
