"""
Module 2 — Phần 1: Quản lý bộ dữ liệu mẫu (UCI theo Bảng 1 bài báo & 2D Demo)
và bộ đọc file CSV/TXT/TSV đầu vào.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine


def _make_synthetic_boundary() -> Dict[str, Any]:
    rng = np.random.default_rng(2020)
    c0 = rng.normal(loc=[2.0, 2.5], scale=0.42, size=(55, 2))
    c1 = rng.normal(loc=[6.2, 2.8], scale=0.85, size=(55, 2))
    c2 = rng.normal(loc=[4.0, 6.4], scale=0.68, size=(55, 2))
    b01 = rng.uniform(low=[3.2, 1.8], high=[4.7, 3.6], size=(12, 2))
    outliers = np.array([[0.2, 7.2], [8.6, 6.9], [8.8, 0.4], [0.4, 0.3], [4.1, 4.3]])

    X = np.vstack([c0, c1, c2, b01, outliers])
    y = np.concatenate([
        np.zeros(len(c0), dtype=int),
        np.ones(len(c1), dtype=int),
        np.full(len(c2), 2, dtype=int),
        np.where(b01[:, 0] < 4.0, 0, 1),
        np.array([2, 1, 1, 0, 2], dtype=int),
    ])
    return {
        "id": "synthetic_2d",
        "name": "2D Mật độ không đều + Nhiễu (Demo trực quan)",
        "description": "182 mẫu 2D, 3 cụm với mật độ khác nhau và các điểm biên/nhiễu — thể hiện rõ tác động của m_i riêng biệt.",
        "X": X,
        "y": y,
        "feature_names": ["X1", "X2"],
        "default_c": 3,
        "recommended_params": {"m": 2.0, "m_L": 1.2, "m_U": 5.0, "alpha": 1.0},
    }


def _make_synthetic_imbalanced() -> Dict[str, Any]:
    rng = np.random.default_rng(7)
    c0 = rng.normal(loc=[2.0, 4.0], scale=0.35, size=(45, 2))
    c1 = rng.normal(loc=[5.6, 4.0], scale=1.25, size=(95, 2))
    X = np.vstack([c0, c1])
    y = np.concatenate([np.zeros(len(c0), dtype=int), np.ones(len(c1), dtype=int)])
    return {
        "id": "synthetic_fig2",
        "name": "2D Cụm lệch kích thước (Minh họa Hình 2 bài báo)",
        "description": "140 mẫu 2D, 2 cụm có bán kính khác nhau rõ rệt (tương tự phân tích biên cụm ở Hình 2).",
        "X": X,
        "y": y,
        "feature_names": ["X1", "X2"],
        "default_c": 2,
        "recommended_params": {"m": 2.0, "m_L": 1.2, "m_U": 6.0, "alpha": 1.5},
    }


def load_builtin_dataset(dataset_id: str) -> Dict[str, Any]:
    if dataset_id == "iris":
        ds = load_iris()
        return {
            "id": "iris",
            "name": "IRIS (UCI - Bảng 5 bài báo)",
            "description": "150 mẫu, 4 thuộc tính, 3 lớp hoa Iris. Tham số bài báo: m_L = 1.1, m_U = 9.1, alpha = 2.5.",
            "X": np.asarray(ds.data, dtype=float),
            "y": np.asarray(ds.target, dtype=int),
            "feature_names": list(ds.feature_names),
            "default_c": 3,
            "recommended_params": {"m": 2.0, "m_L": 1.1, "m_U": 9.1, "alpha": 2.5},
        }
    if dataset_id == "wine":
        ds = load_wine()
        return {
            "id": "wine",
            "name": "WINE (UCI - Bảng 6 bài báo)",
            "description": "178 mẫu, 13 thuộc tính hóa học, 3 loại rượu vang Ý. Tham số bài báo: m_L = 1.1, m_U = 6.1, alpha = 0.7.",
            "X": np.asarray(ds.data, dtype=float),
            "y": np.asarray(ds.target, dtype=int),
            "feature_names": list(ds.feature_names),
            "default_c": 3,
            "recommended_params": {"m": 2.0, "m_L": 1.1, "m_U": 6.1, "alpha": 0.7},
        }
    if dataset_id == "wdbc":
        ds = load_breast_cancer()
        return {
            "id": "wdbc",
            "name": "WDBC Breast Cancer (UCI - Bảng 4 bài báo)",
            "description": "569 mẫu, 30 thuộc tính khối u vú, 2 lớp. Tham số bài báo: m_L = 3.1, m_U = 9.1, alpha = 0.7.",
            "X": np.asarray(ds.data, dtype=float),
            "y": np.asarray(ds.target, dtype=int),
            "feature_names": list(ds.feature_names),
            "default_c": 2,
            "recommended_params": {"m": 2.0, "m_L": 3.1, "m_U": 9.1, "alpha": 0.7},
        }
    if dataset_id == "synthetic_2d":
        return _make_synthetic_boundary()
    if dataset_id == "synthetic_fig2":
        return _make_synthetic_imbalanced()

    raise ValueError(f"Unknown dataset_id: {dataset_id}")


def list_builtin_datasets() -> List[Dict[str, Any]]:
    ids = ["synthetic_2d", "synthetic_fig2", "iris", "wine", "wdbc"]
    result = []
    for ds_id in ids:
        d = load_builtin_dataset(ds_id)
        result.append({
            "id": d["id"],
            "name": d["name"],
            "description": d["description"],
            "n_samples": int(d["X"].shape[0]),
            "n_features": int(d["X"].shape[1]),
            "default_c": d["default_c"],
            "has_labels": d["y"] is not None,
            "recommended_params": d["recommended_params"],
        })
    return result


def parse_csv_text(
    text: str,
    has_header: Optional[bool] = None,
    label_column: Optional[int] = None,
) -> Dict[str, Any]:
    """Đọc dữ liệu CSV/TSV/khoảng trắng, tự nhận diện tiêu đề và cột nhãn."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("File dữ liệu cần ít nhất 2 dòng hợp lệ.")

    for delim in [",", ";", "\t"]:
        if delim in lines[0]:
            delimiter = delim
            break
    else:
        delimiter = " "

    if delimiter == " ":
        rows = [ln.split() for ln in lines]
    else:
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        rows = [[cell.strip() for cell in r] for r in reader if any(cell.strip() for cell in r)]

    if len(rows) < 2:
        raise ValueError("Không đủ dữ liệu để phân cụm.")

    n_cols = len(rows[0])
    if n_cols < 1:
        raise ValueError("Không tìm thấy cột dữ liệu nào.")

    def _is_float(val: str) -> bool:
        try:
            float(val)
            return True
        except ValueError:
            return False

    if has_header is None:
        row0_floats = sum(_is_float(c) for c in rows[0])
        row1_floats = sum(_is_float(c) for c in rows[1])
        has_header = row0_floats < row1_floats

    if has_header:
        headers = rows[0]
        data_rows = rows[1:]
    else:
        headers = [f"Col_{i + 1}" for i in range(n_cols)]
        data_rows = rows

    data_rows = [r for r in data_rows if len(r) == n_cols]
    if len(data_rows) < 2:
        raise ValueError("Số dòng dữ liệu hợp lệ phải >= 2.")

    detected_label_col = label_column
    if detected_label_col is None and n_cols >= 2:
        last_col_vals = [r[-1] for r in data_rows]
        if not all(_is_float(v) for v in last_col_vals):
            detected_label_col = n_cols - 1

    feature_indices = [i for i in range(n_cols) if i != detected_label_col]
    if not feature_indices:
        raise ValueError("Phải có ít nhất 1 cột thuộc tính dạng số.")

    X_list: List[List[float]] = []
    y_raw: List[str] = []
    for row_idx, r in enumerate(data_rows):
        try:
            feats = [float(r[i]) for i in feature_indices]
        except ValueError as exc:
            raise ValueError(
                f"Dòng {row_idx + (2 if has_header else 1)} chứa giá trị không phải số ở cột thuộc tính."
            ) from exc
        X_list.append(feats)
        if detected_label_col is not None:
            y_raw.append(r[detected_label_col])

    X = np.asarray(X_list, dtype=float)
    y: Optional[np.ndarray] = None
    label_names: Optional[List[str]] = None
    if detected_label_col is not None:
        unique_labels = sorted(set(y_raw))
        label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        y = np.asarray([label_map[v] for v in y_raw], dtype=int)
        label_names = unique_labels

    feature_names = [headers[i] for i in feature_indices]
    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "all_headers": headers,
        "label_column": detected_label_col,
        "label_names": label_names,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
    }
