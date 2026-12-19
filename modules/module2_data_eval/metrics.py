"""
Module 2 — Phần 2: Cài đặt 5 độ đo hiệu năng phân cụm theo Mục 4 bài báo Khang et al. (2020)
và Vendramin, Campello, Hruschka (2010), cùng hàm căn chỉnh nhãn để so sánh hai phân hoạch.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment


def _cluster_means(X: np.ndarray, labels: np.ndarray, unique_clusters: np.ndarray) -> np.ndarray:
    means = np.empty((len(unique_clusters), X.shape[1]), dtype=float)
    for idx, c in enumerate(unique_clusters):
        means[idx] = np.mean(X[labels == c], axis=0)
    return means


def davies_bouldin_index(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """DB Index (nhỏ hơn là tốt hơn)."""
    unique = np.unique(labels)
    c_count = len(unique)
    if c_count < 2:
        return None

    means = _cluster_means(X, labels, unique)
    d_bar = np.zeros(c_count, dtype=float)
    for idx, c in enumerate(unique):
        pts = X[labels == c]
        d_bar[idx] = float(np.mean(np.linalg.norm(pts - means[idx], axis=1)))

    d_j_list = []
    for j in range(c_count):
        max_ratio = 0.0
        for k in range(c_count):
            if j == k:
                continue
            inter = float(np.linalg.norm(means[j] - means[k]))
            ratio = float("inf") if inter <= 1e-12 else (d_bar[j] + d_bar[k]) / inter
            if ratio > max_ratio:
                max_ratio = ratio
        d_j_list.append(max_ratio)

    val = float(np.mean(d_j_list))
    return None if not np.isfinite(val) else val


def alternative_silhouette_width_criterion(
    X: np.ndarray,
    labels: np.ndarray,
    eps: float = 1e-6,
) -> Optional[float]:
    """ASWC Index (lớn hơn là tốt hơn)."""
    unique = np.unique(labels)
    if len(unique) < 2:
        return None

    n_samples = X.shape[0]
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)

    cluster_indices = {c: np.where(labels == c)[0] for c in unique}
    scores = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        c_i = labels[i]
        same_idx = cluster_indices[c_i]
        if len(same_idx) <= 1:
            a_i = 0.0
        else:
            a_i = float(np.sum(dist_mat[i, same_idx]) / (len(same_idx) - 1))

        b_i = float("inf")
        for other_c, other_idx in cluster_indices.items():
            if other_c == c_i:
                continue
            d_q = float(np.mean(dist_mat[i, other_idx]))
            if d_q < b_i:
                b_i = d_q

        scores[i] = b_i / (a_i + eps)

    return float(np.mean(scores))


def pbm_index(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """PBM Index (lớn hơn là tốt hơn)."""
    unique = np.unique(labels)
    c_count = len(unique)
    if c_count < 2:
        return None

    grand_mean = np.mean(X, axis=0)
    e1 = float(np.sum(np.linalg.norm(X - grand_mean, axis=1)))

    means = _cluster_means(X, labels, unique)
    ec = 0.0
    for idx, c in enumerate(unique):
        pts = X[labels == c]
        ec += float(np.sum(np.linalg.norm(pts - means[idx], axis=1)))

    if ec <= 1e-12:
        return None

    dc = 0.0
    for j in range(c_count):
        for k in range(j + 1, c_count):
            d = float(np.linalg.norm(means[j] - means[k]))
            if d > dc:
                dc = d

    return float(((1.0 / c_count) * (e1 / ec) * dc) ** 2)


def rand_index(true_labels: np.ndarray, pred_labels: np.ndarray) -> Optional[float]:
    """Rand Index (lớn hơn là tốt hơn, phạm vi [0, 1])."""
    n = len(true_labels)
    if n < 2:
        return None

    same_true = true_labels[:, np.newaxis] == true_labels[np.newaxis, :]
    same_pred = pred_labels[:, np.newaxis] == pred_labels[np.newaxis, :]

    triu_idx = np.triu_indices(n, k=1)
    st = same_true[triu_idx]
    sp = same_pred[triu_idx]

    f11 = int(np.sum(st & sp))
    f00 = int(np.sum((~st) & (~sp)))
    total_pairs = n * (n - 1) / 2.0
    return float((f11 + f00) / total_pairs)


def mean_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray) -> Optional[float]:
    """Mean Accuracy / Optimal Clustering Accuracy (lớn hơn là tốt hơn, phạm vi [0, 1])."""
    n = len(true_labels)
    if n == 0:
        return None

    true_classes = np.unique(true_labels)
    pred_clusters = np.unique(pred_labels)

    cost_matrix = np.zeros((len(true_classes), len(pred_clusters)), dtype=int)
    for i, tc in enumerate(true_classes):
        for j, pc in enumerate(pred_clusters):
            cost_matrix[i, j] = int(np.sum((true_labels == tc) & (pred_labels == pc)))

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    matched = int(cost_matrix[row_ind, col_ind].sum())
    return float(matched / n)


def evaluate_clustering(
    X: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Tính đồng thời cả 5 độ đo DB, ASWC, PBM, RI, MA."""
    result: Dict[str, Optional[float]] = {
        "DB": davies_bouldin_index(X, pred_labels),
        "ASWC": alternative_silhouette_width_criterion(X, pred_labels),
        "PBM": pbm_index(X, pred_labels),
        "RI": None,
        "MA": None,
    }
    if true_labels is not None and len(true_labels) == len(pred_labels):
        result["RI"] = rand_index(true_labels, pred_labels)
        result["MA"] = mean_accuracy(true_labels, pred_labels)
    return result


def align_and_compare_labels(
    ref_labels: np.ndarray,
    other_labels: np.ndarray,
    n_clusters: int,
) -> Dict[str, Any]:
    """
    Khớp tối ưu nhãn cụm của `other_labels` theo `ref_labels` (Hungarian)
    để xác định chính xác những điểm thực sự thay đổi cụm.
    """
    cm = np.zeros((n_clusters, n_clusters), dtype=int)
    for a in range(n_clusters):
        for b in range(n_clusters):
            cm[a, b] = int(np.sum((ref_labels == a) & (other_labels == b)))
    row_ind, col_ind = linear_sum_assignment(-cm)
    other_to_ref = {int(col): int(row) for row, col in zip(row_ind, col_ind)}
    aligned = np.array([other_to_ref.get(int(v), int(v)) for v in other_labels], dtype=int)
    changed_indices = np.where(ref_labels != aligned)[0].tolist()
    return {
        "changed_count": len(changed_indices),
        "changed_ratio": round(len(changed_indices) / float(len(ref_labels)), 4),
        "changed_indices": changed_indices,
        "mcfcm_to_fcm_map": other_to_ref,
    }
