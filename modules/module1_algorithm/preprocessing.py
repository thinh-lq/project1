"""
Module 1 — Phần 3: Tiền xử lý chuẩn hóa thuộc tính, nghịch đảo chuẩn hóa
và chiếu PCA 2D bằng SVD.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

_VALID_NORM_MODES = ("none", "minmax", "zscore")


def normalize_data(X: np.ndarray, mode: str = "none") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Chuẩn hóa dữ liệu: 'none', 'minmax', hoặc 'zscore' và lưu tham số để nghịch đảo."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("Dataset X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dataset X must contain only finite numeric values.")
    if mode not in _VALID_NORM_MODES:
        raise ValueError(f"Unknown normalization mode '{mode}'. Expected one of {_VALID_NORM_MODES}.")

    if mode == "minmax":
        mins = np.min(arr, axis=0)
        maxs = np.max(arr, axis=0)
        span = maxs - mins
        denom = np.where(np.isclose(span, 0.0, rtol=1e-12, atol=1e-15), 1.0, span)
        return (arr - mins) / denom, {
            "mode": "minmax",
            "min": mins,
            "denom": denom,
        }
    if mode == "zscore":
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        safe_std = np.where(np.isclose(std, 0.0, rtol=1e-12, atol=1e-15), 1.0, std)
        return (arr - mean) / safe_std, {
            "mode": "zscore",
            "mean": mean,
            "std": safe_std,
        }
    return arr.copy(), {"mode": "none"}


def inverse_normalize_data(X_norm: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Chuyển dữ liệu hoặc tâm cụm đã chuẩn hóa về không gian thuộc tính gốc."""
    arr = np.asarray(X_norm, dtype=float)
    mode = meta.get("mode", "none")
    if mode == "minmax":
        return arr * np.asarray(meta["denom"], dtype=float) + np.asarray(meta["min"], dtype=float)
    if mode == "zscore":
        return arr * np.asarray(meta["std"], dtype=float) + np.asarray(meta["mean"], dtype=float)
    if mode == "none":
        return arr.copy()
    raise ValueError(f"Unknown normalization mode '{mode}' in metadata.")


def project_to_2d(
    X: np.ndarray,
    centroids_list: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    """Chiếu dữ liệu nhiều chiều (và các tâm cụm) về 2D bằng PCA (SVD)."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("Dataset X must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dataset X must contain only finite numeric values.")

    n_samples, n_features = arr.shape
    c_arrays = [np.asarray(c, dtype=float) for c in centroids_list]
    for c in c_arrays:
        if c.ndim != 2 or c.shape[1] != n_features:
            raise ValueError(
                f"Each centroid matrix must be 2D with {n_features} columns, got {c.shape}."
            )

    if n_features == 1:
        x_2d = np.column_stack([arr[:, 0], np.zeros(n_samples)])
        c_2d = [np.column_stack([c[:, 0], np.zeros(c.shape[0])]) for c in c_arrays]
        return x_2d, c_2d, [1.0, 0.0]

    if n_features == 2:
        return arr.copy(), [c.copy() for c in c_arrays], [1.0, 0.0]

    mean = np.mean(arr, axis=0)
    X_centered = arr - mean
    _, s, vt = np.linalg.svd(X_centered, full_matrices=False)

    if vt.shape[0] >= 2:
        components = vt[:2].T
    else:
        # Trường hợp n_samples == 1 với d > 2: bổ sung trục trực giao giả (toàn 0)
        pad_axis = np.zeros((1, n_features), dtype=float)
        components = np.vstack([vt[:1], pad_axis]).T

    x_2d = X_centered @ components
    c_2d = [(c - mean) @ components for c in c_arrays]

    var = s ** 2
    total_var = float(np.sum(var))
    if total_var > 0.0:
        v0 = float(var[0] / total_var)
        v1 = float(var[1] / total_var) if len(var) >= 2 else 0.0
        explained = [v0, v1]
    else:
        explained = [0.5, 0.5]
    return x_2d, c_2d, explained
