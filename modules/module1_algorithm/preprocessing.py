"""
Module 1 — Phần 3: Tiền xử lý chuẩn hóa thuộc tính, nghịch đảo chuẩn hóa
và chiếu PCA 2D bằng SVD.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from .fuzzification import _coerce_real_2d_array

_VALID_NORM_MODES = ("none", "minmax", "zscore")


def _validate_meta_vector(meta: Dict[str, Any], key: str, n_features: int) -> np.ndarray:
    """Kiểm tra vector tham số chuẩn hóa trong metadata."""
    if key not in meta:
        raise ValueError(f"Normalization metadata is missing required key '{key}'.")
    vec = np.asarray(meta[key], dtype=float)
    if vec.ndim != 1 or vec.shape[0] != n_features:
        raise ValueError(
            f"Metadata key '{key}' must be a 1D array of length {n_features}, got {vec.shape}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Metadata key '{key}' must contain only finite numeric values.")
    return vec


def normalize_data(X: np.ndarray, mode: str = "none") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Chuẩn hóa dữ liệu: 'none', 'minmax', hoặc 'zscore' và lưu tham số để nghịch đảo."""
    arr = _coerce_real_2d_array(X, name="Dataset X", min_samples=1)
    if mode not in _VALID_NORM_MODES:
        raise ValueError(f"Unknown normalization mode '{mode}'. Expected one of {_VALID_NORM_MODES}.")

    if mode == "minmax":
        mins = np.min(arr, axis=0)
        maxs = np.max(arr, axis=0)
        half_span = 0.5 * maxs - 0.5 * mins
        col_scale = np.maximum(np.abs(mins), np.abs(maxs))
        is_const = (half_span <= 0.0) | (half_span <= 1e-12 * col_scale)

        with np.errstate(over="ignore"):
            full_span = maxs - mins
        overflow_cols = (~is_const) & (~np.isfinite(full_span))

        out = np.zeros_like(arr, dtype=float)
        normal_cols = (~is_const) & (~overflow_cols)
        if np.any(normal_cols):
            out[:, normal_cols] = (arr[:, normal_cols] - mins[normal_cols]) / full_span[normal_cols]
        if np.any(overflow_cols):
            out[:, overflow_cols] = (
                0.5 * arr[:, overflow_cols] - 0.5 * mins[overflow_cols]
            ) / half_span[overflow_cols]

        meta: Dict[str, Any] = {
            "mode": "minmax",
            "min": mins,
            "denom": np.where(normal_cols, full_span, 1.0),
        }
        if np.any(overflow_cols):
            meta["half_denom"] = np.where(overflow_cols, half_span, 0.0)
            meta["overflow_mask"] = overflow_cols
        return out, meta

    if mode == "zscore":
        col_scale = np.max(np.abs(arr), axis=0)
        nonzero_scale = col_scale > 0.0
        safe_scale = np.where(nonzero_scale, col_scale, 1.0)
        scaled = arr / safe_scale

        mean_s = np.mean(scaled, axis=0)
        std_s = np.std(scaled, axis=0)
        is_const = (~nonzero_scale) | (std_s <= 1e-12)
        safe_std_s = np.where(is_const, 1.0, std_s)

        out = np.where(is_const, 0.0, (scaled - mean_s) / safe_std_s)
        mean = mean_s * col_scale
        std = np.where(is_const, 1.0, safe_std_s * col_scale)
        return out, {
            "mode": "zscore",
            "mean": mean,
            "std": std,
        }
    return arr.copy(), {"mode": "none"}


def inverse_normalize_data(X_norm: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Chuyển dữ liệu hoặc tâm cụm đã chuẩn hóa về không gian thuộc tính gốc."""
    arr = _coerce_real_2d_array(X_norm, name="X_norm", min_samples=1)
    if not isinstance(meta, dict):
        raise ValueError("Normalization metadata must be a dict.")
    n_features = arr.shape[1]
    mode = meta.get("mode", "none")

    if mode == "minmax":
        mins = _validate_meta_vector(meta, "min", n_features)
        denom = _validate_meta_vector(meta, "denom", n_features)
        out = arr * denom + mins
        if "half_denom" in meta and "overflow_mask" in meta:
            half_denom = _validate_meta_vector(meta, "half_denom", n_features)
            ov_mask = np.asarray(meta["overflow_mask"], dtype=bool)
            if ov_mask.shape != (n_features,):
                raise ValueError(
                    f"Metadata key 'overflow_mask' must have shape ({n_features},), got {ov_mask.shape}."
                )
            if np.any(ov_mask):
                half_term = arr[:, ov_mask] * half_denom[ov_mask]
                out[:, ov_mask] = half_term + (half_term + mins[ov_mask])
        return out
    if mode == "zscore":
        std = _validate_meta_vector(meta, "std", n_features)
        mean = _validate_meta_vector(meta, "mean", n_features)
        return arr * std + mean
    if mode == "none":
        return arr.copy()
    raise ValueError(f"Unknown normalization mode '{mode}' in metadata.")


def project_to_2d(
    X: np.ndarray,
    centroids_list: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    """Chiếu dữ liệu nhiều chiều (và các tâm cụm) về 2D bằng PCA (SVD)."""
    arr = _coerce_real_2d_array(X, name="Dataset X", min_samples=1)
    n_samples, n_features = arr.shape
    c_arrays = [
        _coerce_real_2d_array(c, name=f"centroids_list[{i}]", min_samples=0)
        for i, c in enumerate(centroids_list)
    ]
    for i, c in enumerate(c_arrays):
        if c.shape[1] != n_features:
            raise ValueError(
                f"Each centroid matrix must be 2D with {n_features} columns, got {c.shape} at index {i}."
            )

    if n_features == 1:
        x_2d = np.column_stack([arr[:, 0], np.zeros(n_samples)])
        c_2d = [np.column_stack([c[:, 0], np.zeros(c.shape[0])]) for c in c_arrays]
        col_scale = float(np.max(np.abs(arr)))
        if col_scale > 0.0:
            s_col = arr[:, 0] / col_scale
            var0 = float(np.var(s_col))
            explained = [1.0, 0.0] if var0 > 0.0 else [0.0, 0.0]
        else:
            explained = [0.0, 0.0]
        return x_2d, c_2d, explained

    # Tính mean an toàn tránh overflow trên dữ liệu scale cực lớn (~1e308)
    data_scale = float(np.max(np.abs(arr)))
    if data_scale > 0.0:
        mean = np.mean(arr / data_scale, axis=0) * data_scale
    else:
        mean = np.zeros(n_features, dtype=float)
    X_centered = arr - mean

    if n_features == 2:
        c_scale = float(np.max(np.abs(X_centered)))
        if c_scale > 0.0:
            scaled_c = X_centered / c_scale
            vars_2d = np.sum(scaled_c * scaled_c, axis=0)
            total_var = float(np.sum(vars_2d))
            explained = (
                [float(vars_2d[0] / total_var), float(vars_2d[1] / total_var)]
                if total_var > 0.0
                else [0.0, 0.0]
            )
        else:
            explained = [0.0, 0.0]
        return arr.copy(), [c.copy() for c in c_arrays], explained

    c_scale = float(np.max(np.abs(X_centered)))
    if c_scale == 0.0:
        x_2d = np.zeros((n_samples, 2), dtype=float)
        c_2d = [np.zeros((c.shape[0], 2), dtype=float) for c in c_arrays]
        return x_2d, c_2d, [0.0, 0.0]

    _, s, vt = np.linalg.svd(X_centered / c_scale, full_matrices=False)

    if vt.shape[0] >= 2:
        components = vt[:2].T
    else:
        # Trường hợp n_samples == 1 với d > 2: bổ sung trục trực giao giả (toàn 0)
        pad_axis = np.zeros((1, n_features), dtype=float)
        components = np.vstack([vt[:1], pad_axis]).T

    x_2d = X_centered @ components
    c_2d = [(c - mean) @ components for c in c_arrays]

    var = s * s
    total_var = float(np.sum(var))
    if total_var > 0.0:
        v0 = float(var[0] / total_var)
        v1 = float(var[1] / total_var) if len(var) >= 2 else 0.0
        explained = [v0, v1]
    else:
        explained = [0.0, 0.0]
    return x_2d, c_2d, explained
