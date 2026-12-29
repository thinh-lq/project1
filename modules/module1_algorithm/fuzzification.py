"""
Module 1 — Phần 1: Tính mật độ lân cận delta_i* và hệ số mờ hóa riêng m_i
(Mục 3.1, Công thức 4 trong bài báo Khang et al., Algorithms 2020).
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


def _is_strict_int(value: object) -> bool:
    """Trả về True nếu value là số nguyên thực (loại trừ bool)."""
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def _coerce_real_2d_array(X: np.ndarray, name: str = "Dataset X", min_samples: int = 1) -> np.ndarray:
    """Chuyển đổi và kiểm tra ma trận số thực 2D hữu hạn (loại trừ complex và tràn kiểu)."""
    try:
        raw = np.asarray(X)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to a numeric array.") from exc
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain only real numeric values, not complex numbers.")
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only finite real numeric values.") from exc
    if arr.ndim != 2 or arr.shape[0] < min_samples or arr.shape[1] < 1:
        if min_samples <= 1:
            raise ValueError(f"{name} must be a non-empty 2D array.")
        raise ValueError(f"{name} must be a 2D array with at least {min_samples} samples and 1 feature.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return arr


def _validate_data_matrix(X: np.ndarray) -> np.ndarray:
    """Chuyển đổi và kiểm tra ma trận dữ liệu X (2D, thực, hữu hạn, >= 2 mẫu, >= 1 chiều)."""
    return _coerce_real_2d_array(X, name="Dataset X", min_samples=2)


def _safe_euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Tính ma trận khoảng cách Euclid ||A_i - B_j||_2 trực tiếp theo block với
    chuẩn hóa max-norm trên từng hiệu:
        ||d||_2 = m * sqrt(sum((d / m)^2)),  với m = max_k |d_k|

    Tránh đồng thời:
    - Triệt tiêu số học (catastrophic cancellation) khi có outlier hoặc cụm lệch tâm;
    - Overflow khi giá trị lớn (~1e155..1e308);
    - Underflow khi giá trị nhỏ (~1e-200);
    - Cấp phát tensor (N, M, d) quá lớn gây tràn RAM.
    """
    n_a, n_features = A.shape
    n_b = B.shape[0]
    out = np.zeros((n_a, n_b), dtype=float)
    if n_a == 0 or n_b == 0:
        return out

    # Giới hạn mỗi block khoảng <= 1M phần tử float64 (~8 MB)
    target_pairs = max(1, 1_000_000 // max(1, n_features))
    block_a = max(1, min(n_a, max(16, int(np.sqrt(target_pairs)))))
    block_b = max(1, min(n_b, max(16, target_pairs // block_a)))

    with np.errstate(over="ignore", invalid="ignore"):
        for i0 in range(0, n_a, block_a):
            i1 = min(i0 + block_a, n_a)
            a_blk = A[i0:i1]
            for j0 in range(0, n_b, block_b):
                j1 = min(j0 + block_b, n_b)
                b_blk = B[j0:j1]
                diff = a_blk[:, np.newaxis, :] - b_blk[np.newaxis, :, :]
                m = np.max(np.abs(diff), axis=2)

                block_dist = np.zeros_like(m)
                finite_pos = np.isfinite(m) & (m > 0.0)
                if np.any(finite_pos):
                    safe_m = np.where(finite_pos, m, 1.0)
                    scaled = diff / safe_m[:, :, np.newaxis]
                    block_dist[finite_pos] = (
                        m[finite_pos] * np.sqrt(np.sum(scaled * scaled, axis=2))[finite_pos]
                    )
                inf_mask = np.isinf(m)
                if np.any(inf_mask):
                    block_dist[inf_mask] = np.inf
                out[i0:i1, j0:j1] = block_dist
    return out


def compute_pairwise_distances(X: np.ndarray) -> np.ndarray:
    """
    Tính ma trận khoảng cách Euclid đối xứng delta_ij = ||X_i - X_j||_2 theo block
    nửa tam giác trên, sử dụng chuẩn hóa max-norm để tránh triệt tiêu số học
    (đặc biệt khi dữ liệu có outlier xa hoặc cụm lệch tâm) và tránh overflow/underflow.
    """
    arr = _coerce_real_2d_array(X, name="Dataset X", min_samples=1)
    n_samples, n_features = arr.shape
    dist = np.zeros((n_samples, n_samples), dtype=float)
    if n_samples == 1:
        return dist

    target_pairs = max(1, 1_000_000 // max(1, n_features))
    block = max(1, min(n_samples, max(16, int(np.sqrt(target_pairs)))))

    for i0 in range(0, n_samples, block):
        i1 = min(i0 + block, n_samples)
        d_diag = _safe_euclidean_distances(arr[i0:i1], arr[i0:i1])
        np.fill_diagonal(d_diag, 0.0)
        dist[i0:i1, i0:i1] = d_diag
        for j0 in range(i1, n_samples, block):
            j1 = min(j0 + block, n_samples)
            d_blk = _safe_euclidean_distances(arr[i0:i1], arr[j0:j1])
            dist[i0:i1, j0:j1] = d_blk
            dist[j0:j1, i0:i1] = d_blk.T

    return dist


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
       Dùng `np.partition` để giảm độ phức tạp chọn k láng giềng xuống O(N) mỗi hàng
       (thay vì O(N log N) khi sắp xếp toàn bộ hàng).
       Lưu ý trường hợp biên: k được kẹp tối thiểu bằng 2 để tránh chỉ cộng chính
       khoảng cách delta_ii = 0 khi N/C < 2 (sai khác có chủ đích so với công thức
       gốc khi N < 2C).
    3. Ánh xạ (Công thức 4):
       m_i = m_L + (m_U - m_L) * ((delta_i* - delta_min) / (delta_max - delta_min))^alpha.
    """
    arr = _validate_data_matrix(X)
    n_samples = arr.shape[0]
    if not _is_strict_int(n_clusters) or int(n_clusters) < 2 or int(n_clusters) > n_samples:
        raise ValueError(f"n_clusters must be an integer between 2 and {n_samples}.")

    try:
        m_L = float(m_L)
        m_U = float(m_U)
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("m_L, m_U, and alpha must be real finite numbers.") from exc
    if not np.isfinite(m_L) or m_L <= 1.0:
        raise ValueError("m_L must be finite and strictly greater than 1.0.")
    if not np.isfinite(m_U) or m_U < m_L:
        raise ValueError("m_U must be finite and greater than or equal to m_L.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and strictly greater than 0.")

    # Dịch chuyển & scale nội bộ để tránh tràn tổng delta_star trên dữ liệu cực lớn/nhỏ
    data_min = np.min(arr, axis=0)
    data_max = np.max(arr, axis=0)
    with np.errstate(over="ignore"):
        span = data_max - data_min
        origin = np.where(np.isfinite(span), data_min + 0.5 * span, 0.5 * data_min + 0.5 * data_max)
    shifted = arr - origin
    scale = float(np.max(np.abs(shifted)))

    dist_matrix = compute_pairwise_distances(arr)
    k_neighbors = max(2, min(n_samples, int(n_samples // int(n_clusters))))
    if k_neighbors < n_samples:
        nearest = np.partition(dist_matrix, k_neighbors - 1, axis=1)[:, :k_neighbors]
    else:
        nearest = dist_matrix
    with np.errstate(over="ignore"):
        delta_star = np.sum(nearest, axis=1)

    if scale > 0.0 and not np.all(np.isfinite(delta_star)):
        # Tính m_i từ phiên bản đã scale để tránh inf/inf = NaN nhưng vẫn giữ delta_star gốc
        scaled_dist = compute_pairwise_distances(shifted / scale)
        scaled_nearest = (
            np.partition(scaled_dist, k_neighbors - 1, axis=1)[:, :k_neighbors]
            if k_neighbors < n_samples
            else scaled_dist
        )
        map_delta = np.sum(scaled_nearest, axis=1)
    else:
        map_delta = delta_star

    delta_min = float(np.min(map_delta))
    delta_max = float(np.max(map_delta))
    delta_span = delta_max - delta_min
    delta_scale = max(abs(delta_max), abs(delta_min))

    if delta_span <= 0.0 or delta_span <= 1e-12 * delta_scale:
        m_values = np.full(n_samples, m_L, dtype=float)
    else:
        normalized = np.clip((map_delta - delta_min) / delta_span, 0.0, 1.0)
        m_values = m_L + (m_U - m_L) * np.power(normalized, alpha)

    return m_values, delta_star
