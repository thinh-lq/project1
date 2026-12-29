"""
Các độ đo bổ trợ theo Vendramin et al. (2010) & Bezdek (1984),
hàm đánh giá tổng hợp (`evaluate_clustering`, `evaluate_extended_criteria`),
căn chỉnh nhãn so sánh (`align_and_compare_labels`), và chọn số cụm tối ưu (`rank_candidate_partitions`).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment

from ._common import (
    cluster_means_and_counts,
    intra_and_nearest_inter_distances,
    pair_confusion_counts,
    prepare_X_and_labels,
)
from .aswc import alternative_silhouette_width_criterion
from .db import davies_bouldin_index
from .ma import mean_accuracy
from .pbm import pbm_index
from .ri import rand_index


def silhouette_width_criterion(X: Any, labels: Any) -> Optional[float]:
    """Original Silhouette Width Criterion (SWC) — Công thức (18)–(19) Vendramin (2010)."""
    X_arr, _, unique, inv_idx = prepare_X_and_labels(X, labels)
    c_count = len(unique)
    if c_count < 2 or c_count >= X_arr.shape[0]:
        return None

    a_vals, b_vals, own_counts = intra_and_nearest_inter_distances(X_arr, inv_idx, c_count)
    denom = np.maximum(a_vals, b_vals)
    scores = np.where((own_counts > 1.0) & (denom > 1e-12), (b_vals - a_vals) / denom, 0.0)
    return float(np.mean(scores))


def calinski_harabasz_index(X: Any, labels: Any) -> Optional[float]:
    """Variance Ratio Criterion / Calinski–Harabasz (VRC) — Công thức (1)–(8) Vendramin (2010)."""
    X_arr, _, unique, inv_idx = prepare_X_and_labels(X, labels)
    n_samples = X_arr.shape[0]
    c_count = len(unique)
    if c_count < 2 or c_count >= n_samples:
        return None

    grand_mean = np.mean(X_arr, axis=0)
    means, counts = cluster_means_and_counts(X_arr, inv_idx, c_count)

    trace_w = float(np.sum((X_arr - means[inv_idx]) ** 2))
    if trace_w <= 1e-12:
        return None
    trace_b = float(np.sum(counts[:, np.newaxis] * ((means - grand_mean) ** 2)))
    return float((trace_b / trace_w) * ((n_samples - c_count) / (c_count - 1.0)))


def adjusted_rand_index(true_labels: Any, pred_labels: Any) -> Optional[float]:
    """Adjusted Rand Index (ARI) — Công thức (52) Vendramin (2010)."""
    t_arr = np.asarray(true_labels)
    if len(t_arr) < 2:
        return None
    a, b, c, d = pair_confusion_counts(t_arr, pred_labels)
    m = float(a + b + c + d)
    if m <= 0:
        return None
    expected = ((a + c) * (a + b)) / m
    max_idx = 0.5 * ((a + c) + (a + b))
    denom = max_idx - expected
    if np.isclose(denom, 0.0):
        return 1.0 if (b == 0 and c == 0) else 0.0
    return float((a - expected) / denom)


def jaccard_index(true_labels: Any, pred_labels: Any) -> Optional[float]:
    """Jaccard Coefficient — Công thức (53) Vendramin (2010)."""
    t_arr = np.asarray(true_labels)
    if len(t_arr) < 2:
        return None
    a, b, c, _ = pair_confusion_counts(t_arr, pred_labels)
    denom = a + b + c
    return float(a / denom) if denom > 0 else 1.0


def partition_coefficient(membership: Any) -> Optional[float]:
    """Bezdek Partition Coefficient (PC, 1984) cho ma trận độ thuộc mờ U (N, C)."""
    U = np.asarray(membership, dtype=float)
    if U.ndim != 2 or U.shape[0] == 0:
        return None
    return float(np.sum(U ** 2) / U.shape[0])


def partition_entropy(membership: Any) -> Optional[float]:
    """Bezdek Partition Entropy (PE, 1984) cho ma trận độ thuộc mờ U (N, C)."""
    U = np.asarray(membership, dtype=float)
    if U.ndim != 2 or U.shape[0] == 0:
        return None
    safe_U = np.clip(U, 1e-15, 1.0)
    terms = np.where(U > 0.0, U * np.log(safe_U), 0.0)
    return float(-np.sum(terms) / U.shape[0])


def evaluate_clustering(
    X: Any,
    pred_labels: Any,
    true_labels: Optional[Any] = None,
) -> Dict[str, Optional[float]]:
    """
    Hàm chuẩn theo `contracts.py`:
    Tính đồng thời 5 độ đo cốt lõi từ 5 file riêng (db.py, aswc.py, pbm.py, ri.py, ma.py).
    """
    X_arr = np.asarray(X, dtype=float)
    p_arr = np.asarray(pred_labels)

    result: Dict[str, Optional[float]] = {
        "DB": davies_bouldin_index(X_arr, p_arr),
        "ASWC": alternative_silhouette_width_criterion(X_arr, p_arr),
        "PBM": pbm_index(X_arr, p_arr),
        "RI": None,
        "MA": None,
    }
    if true_labels is not None:
        t_arr = np.asarray(true_labels)
        if len(t_arr) == len(p_arr):
            result["RI"] = rand_index(t_arr, p_arr)
            result["MA"] = mean_accuracy(t_arr, p_arr)
    return result


def evaluate_single_metric(
    metric_key: str,
    X: Any,
    pred_labels: Any,
    true_labels: Optional[Any] = None,
) -> Optional[float]:
    """Tính riêng đúng 1 trong 5 độ đo chính theo khóa ('DB', 'ASWC', 'PBM', 'RI', 'MA')."""
    key = metric_key.upper()
    if key == "DB":
        return davies_bouldin_index(X, pred_labels)
    if key == "ASWC":
        return alternative_silhouette_width_criterion(X, pred_labels)
    if key == "PBM":
        return pbm_index(X, pred_labels)
    if key == "RI":
        if true_labels is None:
            return None
        return rand_index(true_labels, pred_labels)
    if key == "MA":
        if true_labels is None:
            return None
        return mean_accuracy(true_labels, pred_labels)
    raise ValueError(f"Độ đo không hợp lệ: '{metric_key}'. Chọn 1 trong: DB, ASWC, PBM, RI, MA.")


def evaluate_extended_criteria(
    X: Any,
    pred_labels: Any,
    true_labels: Optional[Any] = None,
    membership: Optional[Any] = None,
) -> Dict[str, Optional[float]]:
    """Bộ đánh giá mở rộng kết hợp Khang et al. (2020), Vendramin et al. (2010) và Bezdek (1984)."""
    X_arr = np.asarray(X, dtype=float)
    p_arr = np.asarray(pred_labels)

    res = evaluate_clustering(X_arr, p_arr, true_labels)
    res["SWC"] = silhouette_width_criterion(X_arr, p_arr)
    res["VRC"] = calinski_harabasz_index(X_arr, p_arr)
    res["ARI"] = None
    res["Jaccard"] = None
    res["PC"] = partition_coefficient(membership) if membership is not None else None
    res["PE"] = partition_entropy(membership) if membership is not None else None

    if true_labels is not None:
        t_arr = np.asarray(true_labels)
        if len(t_arr) == len(p_arr):
            res["ARI"] = adjusted_rand_index(t_arr, p_arr)
            res["Jaccard"] = jaccard_index(t_arr, p_arr)

    return res


def align_and_compare_labels(
    ref_labels: Any,
    other_labels: Any,
    n_clusters: Optional[int] = None,
) -> Dict[str, Any]:
    """Khớp tối ưu nhãn cụm của `other_labels` theo `ref_labels` (Hungarian)."""
    ref_arr = np.asarray(ref_labels, dtype=int)
    oth_arr = np.asarray(other_labels, dtype=int)
    if ref_arr.ndim != 1 or oth_arr.ndim != 1 or len(ref_arr) != len(oth_arr):
        raise ValueError("Hai vector nhãn cần so sánh phải cùng chiều dài.")
    if len(ref_arr) == 0:
        return {"changed_count": 0, "changed_ratio": 0.0, "changed_indices": [], "mcfcm_to_fcm_map": {}}

    max_label = int(max(np.max(ref_arr), np.max(oth_arr))) + 1
    k = max(int(n_clusters or 0), max_label)

    cm = np.zeros((k, k), dtype=np.int64)
    if np.min(ref_arr) >= 0 and np.min(oth_arr) >= 0:
        np.add.at(cm, (ref_arr, oth_arr), 1)
    else:
        for a, b in zip(ref_arr, oth_arr):
            cm[int(a), int(b)] += 1

    row_ind, col_ind = linear_sum_assignment(-cm)
    other_to_ref = {int(col): int(row) for row, col in zip(row_ind, col_ind)}
    aligned = np.array([other_to_ref.get(int(v), int(v)) for v in oth_arr], dtype=int)
    changed_indices = np.where(ref_arr != aligned)[0].tolist()

    return {
        "changed_count": len(changed_indices),
        "changed_ratio": round(len(changed_indices) / float(len(ref_arr)), 4),
        "changed_indices": changed_indices,
        "mcfcm_to_fcm_map": other_to_ref,
    }


def rank_candidate_partitions(
    X: Any,
    partitions_by_k: Mapping[int, Any],
) -> Dict[str, Any]:
    """Chấm điểm và bầu chọn số cụm tối ưu k* theo Vendramin et al. (2010)."""
    X_arr = np.asarray(X, dtype=float)
    scores_by_k: Dict[int, Dict[str, Optional[float]]] = {}

    for k, lbls in sorted(partitions_by_k.items()):
        p_arr = np.asarray(lbls)
        scores_by_k[int(k)] = {
            "DB": davies_bouldin_index(X_arr, p_arr),
            "ASWC": alternative_silhouette_width_criterion(X_arr, p_arr),
            "SWC": silhouette_width_criterion(X_arr, p_arr),
            "PBM": pbm_index(X_arr, p_arr),
            "VRC": calinski_harabasz_index(X_arr, p_arr),
        }

    directions = {"DB": "min", "ASWC": "max", "SWC": "max", "PBM": "max", "VRC": "max"}
    best_k_per_criterion: Dict[str, Optional[int]] = {}
    votes: Dict[int, int] = {}

    for crit, mode in directions.items():
        valid_pairs = [
            (k, sc[crit])
            for k, sc in scores_by_k.items()
            if sc[crit] is not None and np.isfinite(sc[crit])
        ]
        if not valid_pairs:
            best_k_per_criterion[crit] = None
            continue
        winner_k = (
            min(valid_pairs, key=lambda item: item[1])[0]
            if mode == "min"
            else max(valid_pairs, key=lambda item: item[1])[0]
        )
        best_k_per_criterion[crit] = winner_k
        votes[winner_k] = votes.get(winner_k, 0) + 1

    consensus_k = max(votes.items(), key=lambda item: item[1])[0] if votes else None
    return {
        "scores_by_k": scores_by_k,
        "best_k_per_criterion": best_k_per_criterion,
        "consensus_k": consensus_k,
        "vote_counts": votes,
    }
