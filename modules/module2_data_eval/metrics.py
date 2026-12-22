"""
Module 2 — Phần 2: Cài đặt các độ đo hiệu năng phân cụm (Clustering Validity Criteria)
bám sát hai tài liệu gốc của dự án:
1. Tran Dinh Khang et al. (2020), "Fuzzy C-Means Clustering Algorithm with Multiple
   Fuzzification Coefficients", Algorithms 2020, 13, 158 (Mục 4, trang 8: DB, ASWC, PBM, RI, MA).
2. Lucas Vendramin, Ricardo J. G. B. Campello, Eduardo R. Hruschka (2010),
   "Relative Clustering Validity Criteria: A Comparative Overview", Statistical Analysis
   and Data Mining 3: 209-235 (SWC, ASWC, PBM, VRC/Calinski-Harabasz, DB, RI, ARI, Jaccard).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Helpers chuẩn hóa đầu vào & ma trận cơ sở (Vectorized)
# ---------------------------------------------------------------------------

def _prepare_X_and_labels(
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


def _cluster_means_and_counts(
    X_arr: np.ndarray,
    inv_idx: np.ndarray,
    c_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tính tâm trung bình X_bar_j và số phần tử N_j cho từng cụm bằng phép toán vector hóa."""
    counts = np.bincount(inv_idx, minlength=c_count).astype(float)
    sums = np.zeros((c_count, X_arr.shape[1]), dtype=float)
    np.add.at(sums, inv_idx, X_arr)
    means = sums / counts[:, np.newaxis]
    return means, counts


def _intra_and_nearest_inter_distances(
    X_arr: np.ndarray,
    inv_idx: np.ndarray,
    c_count: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tính vector hóa khoảng cách trung bình nội cụm a_i và khoảng cách trung bình
    tới cụm lân cận gần nhất b_i cho mọi phần tử i = 1..N (dùng chung cho ASWC và SWC).
    Độ phức tạp O(d * N^2) trên NumPy C-backend (không dùng vòng lặp Python qua N).
    """
    n_samples = X_arr.shape[0]
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)  # (N, N), đường chéo = 0

    # one_hot[j, c] = 1 nếu điểm j thuộc cụm c
    one_hot = np.zeros((n_samples, c_count), dtype=float)
    one_hot[np.arange(n_samples), inv_idx] = 1.0
    counts = np.sum(one_hot, axis=0)  # (C,)

    # sum_dists[i, c] = tổng khoảng cách từ X_i tới mọi điểm thuộc cụm c
    sum_dists = dist_mat @ one_hot  # (N, C)

    # Khoảng cách nội cụm a_i = sum_dists[i, c_i] / (N_{c_i} - 1), bằng 0 nếu N_{c_i} == 1
    own_counts = counts[inv_idx]
    own_sums = sum_dists[np.arange(n_samples), inv_idx]
    a_vals = np.where(own_counts > 1.0, own_sums / np.maximum(own_counts - 1.0, 1.0), 0.0)

    # Khoảng cách liên cụm d_{q, i} = sum_dists[i, q] / N_q với q != c_i
    avg_dists = sum_dists / counts[np.newaxis, :]
    avg_dists[np.arange(n_samples), inv_idx] = np.inf
    b_vals = np.min(avg_dists, axis=1)

    return a_vals, b_vals, own_counts


def _contingency_matrix(labels_a: Any, labels_b: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lập bảng tiếp liên (contingency matrix) O(N) không dùng vòng lặp lồng nhau."""
    a_arr = np.asarray(labels_a)
    b_arr = np.asarray(labels_b)
    if a_arr.ndim != 1 or b_arr.ndim != 1 or len(a_arr) != len(b_arr):
        raise ValueError("Hai vector nhãn phải cùng chiều dài N.")

    uniq_a, inv_a = np.unique(a_arr, return_inverse=True)
    uniq_b, inv_b = np.unique(b_arr, return_inverse=True)
    mat = np.zeros((len(uniq_a), len(uniq_b)), dtype=np.int64)
    np.add.at(mat, (inv_a, inv_b), 1)
    return mat, uniq_a, uniq_b


def _pair_confusion_counts(true_labels: Any, pred_labels: Any) -> Tuple[int, int, int, int]:
    """
    Tính số cặp (a, b, c, d) theo Công thức (51) bài báo Vendramin et al. (2010) trong O(N):
    - a (f_11): cùng lớp thật R và cùng cụm Q
    - b (f_10): cùng lớp thật R nhưng khác cụm Q
    - c (f_01): khác lớp thật R nhưng cùng cụm Q
    - d (f_00): khác lớp thật R và khác cụm Q
    """
    mat, _, _ = _contingency_matrix(true_labels, pred_labels)
    n = int(np.sum(mat))
    total_pairs = n * (n - 1) // 2

    # C(k, 2) = k * (k - 1) // 2
    a = int(np.sum(mat * (mat - 1) // 2))
    row_sums = np.sum(mat, axis=1)
    col_sums = np.sum(mat, axis=0)
    a_plus_b = int(np.sum(row_sums * (row_sums - 1) // 2))
    a_plus_c = int(np.sum(col_sums * (col_sums - 1) // 2))

    b = a_plus_b - a
    c = a_plus_c - a
    d = total_pairs - (a + b + c)
    return a, b, c, d


# ---------------------------------------------------------------------------
# 1. Năm độ đo chính thức trong Mục 4 bài báo MC-FCM (Khang et al., 2020)
# ---------------------------------------------------------------------------

def davies_bouldin_index(X: Any, labels: Any) -> Optional[float]:
    """
    Davies–Bouldin Index (DB) — Công thức (9) Vendramin (2010) & trang 8 Khang (2020):
    DB = (1 / C) * sum_{j=1}^C max_{k != j} [ (d_bar_j + d_bar_k) / ||X_bar_j - X_bar_k|| ].
    Độ đo nội tại: Càng NHỎ càng tốt (↓).
    """
    X_arr, _, unique, inv_idx = _prepare_X_and_labels(X, labels)
    c_count = len(unique)
    if c_count < 2:
        return None

    means, counts = _cluster_means_and_counts(X_arr, inv_idx, c_count)
    point_dists = np.linalg.norm(X_arr - means[inv_idx], axis=1)
    dist_sums = np.bincount(inv_idx, weights=point_dists, minlength=c_count)
    d_bar = dist_sums / counts  # (C,)

    centroid_diff = means[:, np.newaxis, :] - means[np.newaxis, :, :]
    inter_dists = np.linalg.norm(centroid_diff, axis=2)  # (C, C)
    np.fill_diagonal(inter_dists, np.inf)

    if np.any(inter_dists <= 1e-12):
        return None

    spread_ratios = (d_bar[:, np.newaxis] + d_bar[np.newaxis, :]) / inter_dists
    np.fill_diagonal(spread_ratios, -np.inf)
    val = float(np.mean(np.max(spread_ratios, axis=1)))
    return None if not np.isfinite(val) else val


def alternative_silhouette_width_criterion(
    X: Any,
    labels: Any,
    eps: float = 1e-6,
) -> Optional[float]:
    """
    Alternative Silhouette Width Criterion (ASWC) — Công thức (20) Vendramin (2010) & trang 8 Khang (2020):
    ASWC = (1 / N) * sum_{i=1}^N [ b_{k,i} / (a_{k,i} + eps) ].
    Độ đo nội tại: Càng LỚN càng tốt (↑).
    """
    X_arr, _, unique, inv_idx = _prepare_X_and_labels(X, labels)
    c_count = len(unique)
    if c_count < 2:
        return None

    a_vals, b_vals, _ = _intra_and_nearest_inter_distances(X_arr, inv_idx, c_count)
    scores = b_vals / (a_vals + eps)
    return float(np.mean(scores))


def pbm_index(X: Any, labels: Any) -> Optional[float]:
    """
    PBM Index (Pakhira–Bandyopadhyay–Maulik, 2004) — Công thức (21) Vendramin (2010) & trang 8 Khang (2020):
    PBM = ( (1 / C) * (E_1 / E_C) * D_C )^2.
    Độ đo nội tại: Càng LỚN càng tốt (↑).
    """
    X_arr, _, unique, inv_idx = _prepare_X_and_labels(X, labels)
    c_count = len(unique)
    if c_count < 2:
        return None

    grand_mean = np.mean(X_arr, axis=0)
    e1 = float(np.sum(np.linalg.norm(X_arr - grand_mean, axis=1)))

    means, _ = _cluster_means_and_counts(X_arr, inv_idx, c_count)
    ec = float(np.sum(np.linalg.norm(X_arr - means[inv_idx], axis=1)))
    if ec <= 1e-12:
        return None

    centroid_diff = means[:, np.newaxis, :] - means[np.newaxis, :, :]
    dc = float(np.max(np.linalg.norm(centroid_diff, axis=2)))
    return float(((1.0 / c_count) * (e1 / ec) * dc) ** 2)


def rand_index(true_labels: Any, pred_labels: Any) -> Optional[float]:
    """
    Rand Index (RI) — Công thức (51) Vendramin (2010) & trang 8 Khang (2020):
    RI = (f_11 + f_00) / (N * (N - 1) / 2) = (a + d) / (a + b + c + d).
    Tính trong O(N) qua bảng tiếp liên. Càng LỚN càng tốt (↑, miền [0, 1]).
    """
    t_arr = np.asarray(true_labels)
    if len(t_arr) < 2:
        return None
    a, b, c, d = _pair_confusion_counts(t_arr, pred_labels)
    total = a + b + c + d
    return float((a + d) / total) if total > 0 else None


def mean_accuracy(true_labels: Any, pred_labels: Any) -> Optional[float]:
    """
    Mean Accuracy / Optimal Clustering Accuracy (MA — Bảng 2–6 Khang et al., 2020):
    Khớp 1-1 tối ưu giữa nhãn cụm và lớp thật bằng thuật toán Hungarian.
    Độ đo ngoại tại: Càng LỚN càng tốt (↑, miền [0, 1]).
    """
    t_arr = np.asarray(true_labels)
    if len(t_arr) == 0:
        return None
    cost_matrix, _, _ = _contingency_matrix(t_arr, pred_labels)
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    matched = int(cost_matrix[row_ind, col_ind].sum())
    return float(matched / len(t_arr))


# ---------------------------------------------------------------------------
# 2. Các độ đo bổ trợ chuẩn quốc tế từ bài báo Vendramin et al. (2010) & Bezdek (1984)
# ---------------------------------------------------------------------------

def silhouette_width_criterion(X: Any, labels: Any) -> Optional[float]:
    """
    Original Silhouette Width Criterion (SWC) — Công thức (18)–(19) Vendramin (2010):
    s_i = (b_i - a_i) / max(a_i, b_i), quy ước s_i = 0 nếu cụm chỉ có 1 phần tử.
    Ổn định hơn ASWC khi có cụm đơn lẻ hoặc rất co cụm. Miền [-1, 1], càng LỚN càng tốt (↑).
    """
    X_arr, _, unique, inv_idx = _prepare_X_and_labels(X, labels)
    c_count = len(unique)
    if c_count < 2 or c_count >= X_arr.shape[0]:
        return None

    a_vals, b_vals, own_counts = _intra_and_nearest_inter_distances(X_arr, inv_idx, c_count)
    denom = np.maximum(a_vals, b_vals)
    scores = np.where((own_counts > 1.0) & (denom > 1e-12), (b_vals - a_vals) / denom, 0.0)
    return float(np.mean(scores))


def calinski_harabasz_index(X: Any, labels: Any) -> Optional[float]:
    """
    Variance Ratio Criterion / Calinski–Harabasz (VRC) — Công thức (1)–(8) Vendramin (2010):
    VRC = (trace(B) / trace(W)) * ((N - C) / (C - 1)).
    Độ phức tạp tuyến tính O(d * N), nằm trong nhóm Top 4 độ đo tốt nhất bài Vendramin.
    Càng LỚN càng tốt (↑).
    """
    X_arr, _, unique, inv_idx = _prepare_X_and_labels(X, labels)
    n_samples = X_arr.shape[0]
    c_count = len(unique)
    if c_count < 2 or c_count >= n_samples:
        return None

    grand_mean = np.mean(X_arr, axis=0)
    means, counts = _cluster_means_and_counts(X_arr, inv_idx, c_count)

    trace_w = float(np.sum((X_arr - means[inv_idx]) ** 2))
    if trace_w <= 1e-12:
        return None
    trace_b = float(np.sum(counts[:, np.newaxis] * ((means - grand_mean) ** 2)))
    return float((trace_b / trace_w) * ((n_samples - c_count) / (c_count - 1.0)))


def adjusted_rand_index(true_labels: Any, pred_labels: Any) -> Optional[float]:
    """
    Adjusted Rand Index (ARI) — Công thức (52) Vendramin (2010) (Hubert & Arabie, 1985):
    Hiệu chỉnh yếu tố ngẫu nhiên cho Rand Index (rất quan trọng khi số lớp C lớn như ECOLI C=8).
    Miền [-1, 1], phân hoạch ngẫu nhiên ~ 0, khớp tuyệt đối = 1 (↑).
    """
    t_arr = np.asarray(true_labels)
    if len(t_arr) < 2:
        return None
    a, b, c, d = _pair_confusion_counts(t_arr, pred_labels)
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
    """
    Jaccard Coefficient — Công thức (53) Vendramin (2010):
    omega_J = a / (a + b + c) (loại bỏ thành phần trung tính d = f_00 của Rand Index).
    Miền [0, 1], càng LỚN càng tốt (↑).
    """
    t_arr = np.asarray(true_labels)
    if len(t_arr) < 2:
        return None
    a, b, c, _ = _pair_confusion_counts(t_arr, pred_labels)
    denom = a + b + c
    return float(a / denom) if denom > 0 else 1.0


def partition_coefficient(membership: Any) -> Optional[float]:
    """
    Bezdek Partition Coefficient (PC, 1984) dành riêng cho ma trận độ thuộc mờ U (N, C):
    PC = (1 / N) * sum_{i=1}^N sum_{k=1}^C U(i, k)^2.
    Miền [1/C, 1], càng gần 1 phân hoạch càng rõ nét (↑).
    """
    U = np.asarray(membership, dtype=float)
    if U.ndim != 2 or U.shape[0] == 0:
        return None
    return float(np.sum(U ** 2) / U.shape[0])


def partition_entropy(membership: Any) -> Optional[float]:
    """
    Bezdek Partition Entropy (PE, 1984) dành riêng cho ma trận độ thuộc mờ U (N, C):
    PE = -(1 / N) * sum_{i=1}^N sum_{k=1}^C U(i, k) * ln(U(i, k)).
    Miền [0, ln(C)], càng NHỎ độ bất định mờ càng thấp (↓).
    """
    U = np.asarray(membership, dtype=float)
    if U.ndim != 2 or U.shape[0] == 0:
        return None
    safe_U = np.clip(U, 1e-15, 1.0)
    terms = np.where(U > 0.0, U * np.log(safe_U), 0.0)
    return float(-np.sum(terms) / U.shape[0])


# ---------------------------------------------------------------------------
# 3. Các hàm tổng hợp đánh giá & so sánh phân hoạch (Public Contract API)
# ---------------------------------------------------------------------------

def evaluate_clustering(
    X: Any,
    pred_labels: Any,
    true_labels: Optional[Any] = None,
) -> Dict[str, Optional[float]]:
    """
    Hàm chuẩn theo `contracts.py` (Module 3 gọi trực tiếp):
    Tính đồng thời 5 độ đo hiệu năng trong bài báo MC-FCM: DB, ASWC, PBM, RI, MA.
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


def evaluate_extended_criteria(
    X: Any,
    pred_labels: Any,
    true_labels: Optional[Any] = None,
    membership: Optional[Any] = None,
) -> Dict[str, Optional[float]]:
    """
    Bộ đánh giá mở rộng kết hợp đầy đủ bài báo Khang et al. (2020),
    Vendramin et al. (2010) và chỉ số mờ Bezdek (1984):
    - Nội tại (Hard): DB (↓), ASWC (↑), SWC (↑), PBM (↑), VRC (↑)
    - Nội tại mờ (Fuzzy, khi có U): PC (↑), PE (↓)
    - Ngoại tại (khi có nhãn gốc): RI (↑), ARI (↑), Jaccard (↑), MA (↑)
    """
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
    """
    Khớp tối ưu nhãn cụm của `other_labels` theo `ref_labels` (Hungarian)
    để xác định chính xác những điểm thực sự thay đổi cụm (xử lý an toàn cả khi có cụm rỗng).
    """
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
    """
    Ứng dụng trực tiếp phương pháp chọn số cụm tối ưu k* bằng các độ đo tương đối
    (Relative Validity Criteria — Mục 1 & Mục 2 bài báo Vendramin et al., 2010):
    Nhận vào các phân hoạch ứng viên theo từng số cụm `k` (ví dụ {2: labels_2, 3: labels_3, ...}),
    chấm điểm trên 5 tiêu chí nội tại (DB ↓, ASWC ↑, SWC ↑, PBM ↑, VRC ↑) và bầu chọn k* tốt nhất.
    """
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
