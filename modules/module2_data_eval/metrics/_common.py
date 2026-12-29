"""
Hàm dùng chung (vectorized) cho các độ đo trong gói `modules.module2_data_eval.metrics`.
"""

from __future__ import annotations

from typing import Any, Tuple
import numpy as np


def prepare_X_and_labels(
    X: Any,
    labels: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa X (N, d) và labels (N,), trả về kèm unique_clusters và inverse_idx."""
    X_arr = np.asarray(X, dtype=float)
    lbl_arr = np.asarray(labels)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, np.newaxis]
    if X_arr.ndim != 2:
        raise ValueError("Dữ liệu X phải là ma trận 2 chiều (N, d).")
    if lbl_arr.ndim != 1 or len(lbl_arr) != X_arr.shape[0]:
        raise ValueError("Vector nhãn cụm phải là mảng 1 chiều có cùng số phần tử N với X.")
    if X_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 phần tử để đánh giá phân cụm.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Dữ liệu X chứa giá trị NaN hoặc Inf không hợp lệ.")

    unique_clusters, inv_idx = np.unique(lbl_arr, return_inverse=True)
    return X_arr, lbl_arr, unique_clusters, inv_idx


def cluster_means_and_counts(
    X_arr: np.ndarray,
    inv_idx: np.ndarray,
    c_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tính tâm trung bình X_bar_j và số phần tử N_j cho từng cụm."""
    counts = np.bincount(inv_idx, minlength=c_count).astype(float)
    sums = np.zeros((c_count, X_arr.shape[1]), dtype=float)
    np.add.at(sums, inv_idx, X_arr)
    means = sums / counts[:, np.newaxis]
    return means, counts


def intra_and_nearest_inter_distances(
    X_arr: np.ndarray,
    inv_idx: np.ndarray,
    c_count: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tính vector hóa khoảng cách trung bình nội cụm a_i và khoảng cách trung bình
    tới cụm lân cận gần nhất b_i cho mọi phần tử i = 1..N (dùng chung cho ASWC và SWC).
    """
    n_samples = X_arr.shape[0]
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)

    one_hot = np.zeros((n_samples, c_count), dtype=float)
    one_hot[np.arange(n_samples), inv_idx] = 1.0
    counts = np.sum(one_hot, axis=0)

    sum_dists = dist_mat @ one_hot
    own_counts = counts[inv_idx]
    own_sums = sum_dists[np.arange(n_samples), inv_idx]
    a_vals = np.where(own_counts > 1.0, own_sums / np.maximum(own_counts - 1.0, 1.0), 0.0)

    avg_dists = sum_dists / counts[np.newaxis, :]
    avg_dists[np.arange(n_samples), inv_idx] = np.inf
    b_vals = np.min(avg_dists, axis=1)

    return a_vals, b_vals, own_counts


def contingency_matrix(labels_a: Any, labels_b: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lập bảng tiếp liên (contingency matrix) trong O(N)."""
    a_arr = np.asarray(labels_a)
    b_arr = np.asarray(labels_b)
    if a_arr.ndim != 1 or b_arr.ndim != 1 or len(a_arr) != len(b_arr):
        raise ValueError("Hai vector nhãn phải cùng chiều dài N.")

    uniq_a, inv_a = np.unique(a_arr, return_inverse=True)
    uniq_b, inv_b = np.unique(b_arr, return_inverse=True)
    mat = np.zeros((len(uniq_a), len(uniq_b)), dtype=np.int64)
    np.add.at(mat, (inv_a, inv_b), 1)
    return mat, uniq_a, uniq_b


def pair_confusion_counts(true_labels: Any, pred_labels: Any) -> Tuple[int, int, int, int]:
    """
    Tính số cặp (a, b, c, d) theo Công thức (51) Vendramin et al. (2010) trong O(N):
    - a (f_11): cùng lớp thật R và cùng cụm Q
    - b (f_10): cùng lớp thật R nhưng khác cụm Q
    - c (f_01): khác lớp thật R nhưng cùng cụm Q
    - d (f_00): khác lớp thật R và khác cụm Q
    """
    mat, _, _ = contingency_matrix(true_labels, pred_labels)
    n = int(np.sum(mat))
    total_pairs = n * (n - 1) // 2

    a = int(np.sum(mat * (mat - 1) // 2))
    row_sums = np.sum(mat, axis=1)
    col_sums = np.sum(mat, axis=0)
    a_plus_b = int(np.sum(row_sums * (row_sums - 1) // 2))
    a_plus_c = int(np.sum(col_sums * (col_sums - 1) // 2))

    b = a_plus_b - a
    c = a_plus_c - a
    d = total_pairs - (a + b + c)
    return a, b, c, d
