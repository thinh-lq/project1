"""
Module 1 — Phần 3: Tiền xử lý chuẩn hóa thuộc tính và chiếu PCA 2D.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np


def normalize_data(X: np.ndarray, mode: str = "none") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Chuẩn hóa dữ liệu: 'none', 'minmax', hoặc 'zscore'."""
    X = np.asarray(X, dtype=float)
    if mode == "minmax":
        mins = np.min(X, axis=0)
        maxs = np.max(X, axis=0)
        denom = np.where(np.isclose(maxs - mins, 0.0), 1.0, maxs - mins)
        return (X - mins) / denom, {"mode": "minmax"}
    if mode == "zscore":
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(np.isclose(std, 0.0), 1.0, std)
        return (X - mean) / std, {"mode": "zscore"}
    return X.copy(), {"mode": "none"}


def project_to_2d(
    X: np.ndarray,
    centroids_list: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    """Chiếu dữ liệu nhiều chiều (và các tâm cụm) về 2D bằng PCA (SVD)."""
    n_samples, n_features = X.shape
    if n_features == 1:
        x_2d = np.column_stack([X[:, 0], np.zeros(n_samples)])
        c_2d = [np.column_stack([c[:, 0], np.zeros(c.shape[0])]) for c in centroids_list]
        return x_2d, c_2d, [1.0, 0.0]

    if n_features == 2:
        return X.copy(), [c.copy() for c in centroids_list], [1.0, 0.0]

    mean = np.mean(X, axis=0)
    X_centered = X - mean
    _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
    components = vt[:2].T
    x_2d = X_centered @ components
    c_2d = [(c - mean) @ components for c in centroids_list]

    var = s ** 2
    total_var = float(np.sum(var))
    explained = [float(var[0] / total_var), float(var[1] / total_var)] if total_var > 0 else [0.5, 0.5]
    return x_2d, c_2d, explained
