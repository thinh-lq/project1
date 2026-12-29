"""
Gói độ đo hiệu năng phân cụm — tách riêng 5 độ đo cốt lõi thành 5 file Python độc lập:
- `db.py`   : Davies–Bouldin Index (DB ↓)
- `aswc.py` : Alternative Silhouette Width Criterion (ASWC ↑)
- `pbm.py`  : PBM Index (PBM ↑)
- `ri.py`   : Rand Index (RI ↑)
- `ma.py`   : Mean Accuracy (MA ↑)
"""

from .aswc import alternative_silhouette_width_criterion
from .db import davies_bouldin_index
from .extended import (
    adjusted_rand_index,
    align_and_compare_labels,
    calinski_harabasz_index,
    evaluate_clustering,
    evaluate_extended_criteria,
    evaluate_single_metric,
    jaccard_index,
    partition_coefficient,
    partition_entropy,
    rank_candidate_partitions,
    silhouette_width_criterion,
)
from .ma import mean_accuracy
from .pbm import pbm_index
from .ri import rand_index

CORE_METRIC_SPECS = {
    "DB": {
        "key": "DB",
        "name": "Davies–Bouldin Index (DB)",
        "file": "modules/module2_data_eval/metrics/db.py",
        "type": "Nội tại (không cần nhãn)",
        "higher_is_better": False,
        "direction_label": "Nhỏ hơn là tốt hơn (↓)",
        "description": "Đo tỉ lệ độ phân tán trong cụm chia cho khoảng cách giữa các tâm cụm.",
    },
    "ASWC": {
        "key": "ASWC",
        "name": "Alternative Silhouette Width Criterion (ASWC)",
        "file": "modules/module2_data_eval/metrics/aswc.py",
        "type": "Nội tại (không cần nhãn)",
        "higher_is_better": True,
        "direction_label": "Lớn hơn là tốt hơn (↑)",
        "description": "Trung bình tỉ số khoảng cách tới cụm lân cận gần nhất chia cho khoảng cách nội cụm.",
    },
    "PBM": {
        "key": "PBM",
        "name": "PBM Index",
        "file": "modules/module2_data_eval/metrics/pbm.py",
        "type": "Nội tại (không cần nhãn)",
        "higher_is_better": True,
        "direction_label": "Lớn hơn là tốt hơn (↑)",
        "description": "Kết hợp độ nén nội cụm (E_C) và khoảng cách lớn nhất giữa hai tâm cụm (D_C).",
    },
    "RI": {
        "key": "RI",
        "name": "Rand Index (RI)",
        "file": "modules/module2_data_eval/metrics/ri.py",
        "type": "Ngoại tại (cần nhãn gốc)",
        "higher_is_better": True,
        "direction_label": "Lớn hơn là tốt hơn (↑, tối đa 1.0)",
        "description": "Tỷ lệ các cặp phần tử được xếp đồng thuận với nhãn gốc (cùng lớp–cùng cụm hoặc khác–khác).",
    },
    "MA": {
        "key": "MA",
        "name": "Mean Accuracy (MA)",
        "file": "modules/module2_data_eval/metrics/ma.py",
        "type": "Ngoại tại (cần nhãn gốc)",
        "higher_is_better": True,
        "direction_label": "Lớn hơn là tốt hơn (↑, tối đa 1.0)",
        "description": "Tỷ lệ phần tử phân cụm đúng sau khi khớp tối ưu 1-1 giữa cụm và nhãn gốc (Hungarian).",
    },
}

__all__ = [
    "CORE_METRIC_SPECS",
    "davies_bouldin_index",
    "alternative_silhouette_width_criterion",
    "pbm_index",
    "rand_index",
    "mean_accuracy",
    "silhouette_width_criterion",
    "calinski_harabasz_index",
    "adjusted_rand_index",
    "jaccard_index",
    "partition_coefficient",
    "partition_entropy",
    "evaluate_clustering",
    "evaluate_single_metric",
    "evaluate_extended_criteria",
    "align_and_compare_labels",
    "rank_candidate_partitions",
]
