"""
Shared Data Contracts (Hợp đồng giao tiếp) giữa 3 module độc lập.

3 thành viên chỉ cần tuân thủ đúng cấu trúc đầu vào/đầu ra dưới đây
để có thể lập trình và kiểm thử độc lập song song mà không xung đột code:

- Module 1 (`modules.module1_algorithm`): Thuật toán FCM, MC-FCM, tính m_i, chuẩn hóa & PCA 2D.
- Module 2 (`modules.module2_data_eval`): Dữ liệu mẫu, đọc CSV, 5 độ đo hiệu năng & so khớp nhãn.
- Module 3 (`modules.module3_web_ui`): Web Server API & Giao diện tương tác.
"""

from __future__ import annotations

from typing import Dict, List, Optional, TypedDict
import numpy as np


class ClusteringResult(TypedDict):
    """Đầu ra chuẩn của Module 1 (run_fcm / run_mcfcm / run_fcmt2i)."""
    algorithm: str                    # "FCM", "MC-FCM" hoặc "FCMT2I"
    centroids: np.ndarray             # shape (C, d)
    initial_centroids: np.ndarray     # shape (C, d)
    membership: np.ndarray            # shape (N, C), tổng mỗi hàng = 1
    labels: np.ndarray                # shape (N,), giá trị 0..C-1
    m_values: np.ndarray              # shape (N,), m_i > 1
    delta_star: Optional[np.ndarray]  # shape (N,) cho MC-FCM (None nếu custom_m/FCM/FCMT2I)
    iterations: int
    converged: bool
    objective_history: List[float]
    shift_history: List[float]
    final_objective: float


class DatasetBundle(TypedDict):
    """Đầu ra chuẩn của Module 2 (load_builtin_dataset / parse_csv_text)."""
    id: str
    name: str
    description: str
    X: np.ndarray                     # shape (N, d)
    y: Optional[np.ndarray]           # shape (N,) hoặc None nếu không có nhãn
    feature_names: List[str]
    default_c: int
    recommended_params: Dict[str, float]


class MetricsResult(TypedDict):
    """Đầu ra chuẩn của Module 2 (evaluate_clustering)."""
    DB: Optional[float]               # Davies-Bouldin (nhỏ hơn tốt hơn)
    ASWC: Optional[float]             # Alternative Silhouette Width (lớn hơn tốt hơn)
    PBM: Optional[float]              # PBM Index (lớn hơn tốt hơn)
    RI: Optional[float]               # Rand Index (lớn hơn tốt hơn, cần nhãn)
    MA: Optional[float]               # Mean Accuracy (lớn hơn tốt hơn, cần nhãn)
