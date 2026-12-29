"""
Module 2 — Phần 1: Quản lý 6 bộ dữ liệu chuẩn quốc tế (5 bộ UCI: IRIS, WINE, WDBC,
ECOLI, HEART và bộ 2D kinh điển RUSPINI 1970), cùng bộ đọc & làm sạch tệp CSV/TXT/TSV
đầu vào và thống kê chất lượng dữ liệu.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

DATA_DIR = Path(__file__).resolve().parent / "data"

MISSING_TOKENS: Set[str] = {"", "?", "na", "n/a", "nan", "null", "none", "-"}

LABEL_HEADER_KEYWORDS: Set[str] = {
    "label", "labels", "class", "classes", "target", "species",
    "diagnosis", "outcome", "cluster", "nhãn", "nhan", "loai",
    "phan_khuc", "segment", "y", "num", "category",
}

ID_HEADER_KEYWORDS: Set[str] = {
    "id", "index", "idx", "stt", "rownames", "row_id",
    "sample_id", "seq_name", "sequence_name", "unnamed: 0",
}


# ---------------------------------------------------------------------------
# 1. Sáu bộ dữ liệu chuẩn quốc tế tích hợp sẵn (5 UCI + RUSPINI 1970)
# ---------------------------------------------------------------------------

def _load_iris() -> Dict[str, Any]:
    ds = load_iris()
    return {
        "id": "iris",
        "name": "IRIS",
        "description": "150 mẫu, 4 thuộc tính đài & cánh hoa, 3 loài hoa Iris (1 cụm tách biệt, 2 cụm giao thoa biên). Tham số gợi ý: m_L = 1.1, m_U = 9.1, alpha = 2.5.",
        "X": np.asarray(ds.data, dtype=float),
        "y": np.asarray(ds.target, dtype=int),
        "feature_names": list(ds.feature_names),
        "default_c": 3,
        "recommended_params": {"m": 2.0, "m_L": 1.1, "m_U": 9.1, "alpha": 2.5},
    }


def _load_wine() -> Dict[str, Any]:
    ds = load_wine()
    return {
        "id": "wine",
        "name": "WINE",
        "description": "178 mẫu, 13 thành phần hóa học, 3 loại rượu vang Ý (thang đo thuộc tính chênh lệch lớn). Tham số gợi ý: m_L = 1.1, m_U = 6.1, alpha = 0.7.",
        "X": np.asarray(ds.data, dtype=float),
        "y": np.asarray(ds.target, dtype=int),
        "feature_names": list(ds.feature_names),
        "default_c": 3,
        "recommended_params": {"m": 2.0, "m_L": 1.1, "m_U": 6.1, "alpha": 0.7},
    }


def _load_wdbc() -> Dict[str, Any]:
    ds = load_breast_cancer()
    return {
        "id": "wdbc",
        "name": "WDBC Breast Cancer",
        "description": "569 mẫu, 30 thuộc tính khối u vú, 2 lớp lành tính/ác tính (số chiều và quy mô mẫu lớn). Tham số gợi ý: m_L = 3.1, m_U = 9.1, alpha = 0.7.",
        "X": np.asarray(ds.data, dtype=float),
        "y": np.asarray(ds.target, dtype=int),
        "feature_names": list(ds.feature_names),
        "default_c": 2,
        "recommended_params": {"m": 2.0, "m_L": 3.1, "m_U": 9.1, "alpha": 0.7},
    }


def _load_ecoli() -> Dict[str, Any]:
    """Bộ ECOLI từ UCI: 336 mẫu, 7 thuộc tính sinh học, 8 chủng vi khuẩn mất cân bằng mạnh."""
    path = DATA_DIR / "ecoli.data"
    rows = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    X = np.array([[float(v) for v in r[1:8]] for r in rows], dtype=float)
    raw_labels = [r[8] for r in rows]
    classes = sorted(set(raw_labels))
    cls_map = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_map[c] for c in raw_labels], dtype=int)
    return {
        "id": "ecoli",
        "name": "ECOLI",
        "description": "336 mẫu, 7 đặc trưng sinh học của 8 chủng vi khuẩn E. coli (số cụm lớn, mất cân bằng mật độ mạnh). Tham số gợi ý: m_L = 5.5, m_U = 6.5, alpha = 0.1.",
        "X": X,
        "y": y,
        "feature_names": ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2"],
        "default_c": 8,
        "recommended_params": {"m": 2.0, "m_L": 5.5, "m_U": 6.5, "alpha": 0.1},
    }


def _load_heart() -> Dict[str, Any]:
    """
    Bộ HEART Cleveland từ UCI: 303 mẫu, 13 triệu chứng lâm sàng (6 ô khuyết '?'
    được điền bằng trung vị cột), 2 lớp chẩn đoán bệnh tim.
    """
    path = DATA_DIR / "heart_cleveland.data"
    rows = [ln.strip().split(",") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    X = np.array(
        [[np.nan if v.strip() == "?" else float(v) for v in r[:13]] for r in rows],
        dtype=float,
    )
    medians = np.nanmedian(X, axis=0)
    nan_rows, nan_cols = np.where(np.isnan(X))
    X[nan_rows, nan_cols] = medians[nan_cols]
    y = np.array([0 if int(float(r[13])) == 0 else 1 for r in rows], dtype=int)
    return {
        "id": "heart",
        "name": "HEART Disease",
        "description": "303 bệnh nhân, 13 triệu chứng lâm sàng, 2 lớp chẩn đoán bệnh tim (chứa giá trị khuyết và độ chồng lấn cao). Tham số gợi ý: m_L = 1.1, m_U = 4.1, alpha = 1.7.",
        "X": X,
        "y": y,
        "feature_names": [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal",
        ],
        "default_c": 2,
        "recommended_params": {"m": 2.0, "m_L": 1.1, "m_U": 4.1, "alpha": 1.7},
    }


def _load_ruspini() -> Dict[str, Any]:
    """
    Bộ dữ liệu kinh điển Ruspini (1970): 75 điểm 2D gốc chia thành 4 cụm tự nhiên
    kèm 3 điểm cầu nối ở vùng ranh giới (trực quan hóa 2D nguyên bản không cần PCA).
    """
    path = DATA_DIR / "ruspini.csv"
    rows = [ln.strip().split(",") for ln in path.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    X = np.array([[float(r[1]), float(r[2])] for r in rows], dtype=float)
    y = np.array([0] * 20 + [1] * 23 + [2] * 17 + [3] * 15, dtype=int)
    return {
        "id": "ruspini",
        "name": "RUSPINI 1970",
        "description": "75 mẫu 2D gốc, 4 cụm tự nhiên kèm điểm cầu nối — bộ chuẩn kinh điển lịch sử phân cụm mờ (không cần chiếu PCA).",
        "X": X,
        "y": y,
        "feature_names": ["x", "y"],
        "default_c": 4,
        "recommended_params": {"m": 2.0, "m_L": 1.2, "m_U": 4.5, "alpha": 1.2},
    }


DATASET_REGISTRY: Dict[str, Callable[[], Dict[str, Any]]] = {
    "iris": _load_iris,
    "wine": _load_wine,
    "wdbc": _load_wdbc,
    "ecoli": _load_ecoli,
    "heart": _load_heart,
    "ruspini": _load_ruspini,
}


def load_builtin_dataset(dataset_id: str) -> Dict[str, Any]:
    """Tải bộ dữ liệu chuẩn theo ID."""
    loader = DATASET_REGISTRY.get(dataset_id)
    if loader is None:
        valid = ", ".join(DATASET_REGISTRY.keys())
        raise ValueError(f"Không tìm thấy bộ dữ liệu '{dataset_id}'. Các ID hợp lệ: {valid}")
    return loader()


def list_builtin_datasets() -> List[Dict[str, Any]]:
    """Liệt kê thông tin tóm tắt cả 6 bộ dữ liệu chuẩn tích hợp sẵn."""
    result = []
    for ds_id in DATASET_REGISTRY:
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


# ---------------------------------------------------------------------------
# 2. Bộ đọc & làm sạch dữ liệu CSV / TXT / TSV đầu vào
# ---------------------------------------------------------------------------

def _is_finite_float(val: str) -> bool:
    if val.strip().lower() in MISSING_TOKENS:
        return False
    try:
        num = float(val)
        return bool(np.isfinite(num))
    except ValueError:
        return False


def _is_missing_or_float(val: str) -> bool:
    return val.strip().lower() in MISSING_TOKENS or _is_finite_float(val)


def _detect_delimiter(lines: List[str]) -> str:
    """Nhận diện dấu phân cách ổn định trên nhiều dòng đầu tiên."""
    probe = lines[: min(15, len(lines))]
    best_delim = " "
    best_score = 0

    for delim in [",", ";", "\t"]:
        counts = [len(next(csv.reader([ln], delimiter=delim))) for ln in probe]
        if counts[0] > 1 and len(set(counts)) == 1:
            if counts[0] > best_score:
                best_score = counts[0]
                best_delim = delim

    if best_score > 1:
        return best_delim

    for delim in [",", ";", "\t"]:
        counts = [ln.count(delim) for ln in probe]
        if min(counts) >= 1:
            return delim
    return " "


def _is_sequential_index_column(col_vals: List[str], header_name: str) -> bool:
    """Phát hiện cột số thứ tự (0,1,2... hoặc 1,2,3...) có tên kiểu id/stt/rownames."""
    h_norm = header_name.strip().lower()
    if h_norm not in ID_HEADER_KEYWORDS and h_norm != "":
        return False
    try:
        nums = [float(v) for v in col_vals]
    except ValueError:
        return False
    if len(nums) < 3:
        return False
    ints = [int(round(x)) for x in nums]
    if not np.allclose(nums, ints):
        return False
    return ints == list(range(len(ints))) or ints == list(range(1, len(ints) + 1))


def parse_csv_text(
    text: str,
    has_header: Optional[bool] = None,
    label_column: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Đọc và làm sạch dữ liệu CSV / TSV / chấm phẩy / khoảng trắng.

    Tính năng:
    - Tự động xử lý UTF-8 BOM (tệp xuất từ Excel) và bỏ qua dòng chú thích (#, %).
    - Tự động nhận diện dấu phân cách và dòng tiêu đề (header).
    - Tự động loại bỏ cột mã định danh chuỗi (ví dụ: AAT_ECOLI) hoặc cột STT (rownames/id).
    - Tự động nhận diện cột nhãn (cả nhãn chữ lẫn nhãn số có tiêu đề 'label', 'class', 'target'...).
      Truyền `label_column=-1` nếu muốn ép không dùng cột nhãn nào.
    - Tự động điền giá trị khuyết ('?', 'NA', 'NaN', ô trống) bằng trung vị (median) của cột.
    """
    cleaned_text = text.lstrip("\ufeff")
    lines = [
        ln.strip()
        for ln in cleaned_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith(("#", "%"))
    ]
    if len(lines) < 2:
        raise ValueError("File dữ liệu cần ít nhất 2 dòng hợp lệ.")

    delimiter = _detect_delimiter(lines)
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

    if has_header is None:
        row0_num = sum(_is_finite_float(c) for c in rows[0])
        row1_num = sum(_is_finite_float(c) for c in rows[1])
        has_header = (row0_num < row1_num) or (row0_num == 0)

    if has_header:
        headers = [h if h else f"Col_{i + 1}" for i, h in enumerate(rows[0])]
        raw_data_rows = rows[1:]
    else:
        headers = [f"Col_{i + 1}" for i in range(n_cols)]
        raw_data_rows = rows

    dropped_rows = 0
    data_rows: List[List[str]] = []
    for r in raw_data_rows:
        if len(r) == n_cols:
            data_rows.append(r)
        else:
            dropped_rows += 1

    if len(data_rows) < 2:
        raise ValueError("Số dòng dữ liệu hợp lệ cùng số cột phải >= 2.")

    n_rows = len(data_rows)

    explicit_no_label = (label_column == -1)
    detected_label_col: Optional[int] = None if explicit_no_label else label_column

    if detected_label_col is not None and not (0 <= detected_label_col < n_cols):
        raise ValueError(f"Chỉ số cột nhãn ({detected_label_col}) nằm ngoài phạm vi 0..{n_cols - 1}.")

    if not explicit_no_label and detected_label_col is None and n_cols >= 2:
        headers_lower = [h.strip().lower() for h in headers]
        has_x_coord = "x" in headers_lower
        for col_idx in reversed(range(n_cols)):
            h_low = headers_lower[col_idx]
            if h_low in LABEL_HEADER_KEYWORDS:
                # Tránh nhầm cột tọa độ 2D (x, y) thành cột nhãn lớp
                if h_low == "y" and has_x_coord:
                    continue
                col_vals = [r[col_idx] for r in data_rows]
                # Nếu cột khớp tên nhãn nhưng chứa toàn số liên tục nhiều giá trị khác nhau -> không phải nhãn
                if all(_is_missing_or_float(v) for v in col_vals):
                    n_unique = len(set(col_vals))
                    if n_unique > min(20, max(2, int(0.4 * n_rows))):
                        continue
                detected_label_col = col_idx
                break

        if detected_label_col is None:
            for candidate in (n_cols - 1, 0):
                col_vals = [r[candidate] for r in data_rows]
                if not all(_is_missing_or_float(v) for v in col_vals):
                    n_unique = len(set(col_vals))
                    if 1 <= n_unique <= max(2, int(0.5 * n_rows)):
                        detected_label_col = candidate
                        break

    excluded_id_cols: List[int] = []
    for col_idx in range(n_cols):
        if col_idx == detected_label_col:
            continue
        col_vals = [r[col_idx] for r in data_rows]
        h_lower = headers[col_idx].strip().lower()

        if _is_sequential_index_column(col_vals, headers[col_idx]) and (n_cols - len(excluded_id_cols) > 2):
            excluded_id_cols.append(col_idx)
            continue

        if not all(_is_missing_or_float(v) for v in col_vals):
            if h_lower in ID_HEADER_KEYWORDS or len(set(col_vals)) > int(0.7 * n_rows):
                excluded_id_cols.append(col_idx)

    feature_indices = [
        i for i in range(n_cols)
        if i != detected_label_col and i not in excluded_id_cols
    ]
    if not feature_indices:
        raise ValueError("Phải có ít nhất 1 cột thuộc tính dạng số sau khi tách nhãn/ID.")

    X_mat = np.empty((n_rows, len(feature_indices)), dtype=float)
    y_raw: List[str] = []

    for row_idx, r in enumerate(data_rows):
        for feat_pos, col_idx in enumerate(feature_indices):
            cell = r[col_idx].strip()
            if cell.lower() in MISSING_TOKENS:
                X_mat[row_idx, feat_pos] = np.nan
            else:
                try:
                    val = float(cell)
                except ValueError as exc:
                    line_no = row_idx + (2 if has_header else 1)
                    raise ValueError(
                        f"Dòng {line_no}, cột '{headers[col_idx]}' chứa giá trị không phải số: '{cell}'."
                    ) from exc
                X_mat[row_idx, feat_pos] = val if np.isfinite(val) else np.nan

        if detected_label_col is not None:
            y_raw.append(r[detected_label_col].strip())

    nan_mask = np.isnan(X_mat)
    imputed_count = int(np.sum(nan_mask))
    if imputed_count > 0:
        if np.any(np.all(nan_mask, axis=0)):
            bad_col = int(np.where(np.all(nan_mask, axis=0))[0][0])
            raise ValueError(f"Cột thuộc tính '{headers[feature_indices[bad_col]]}' không có giá trị số hợp lệ nào.")
        medians = np.nanmedian(X_mat, axis=0)
        nan_r, nan_c = np.where(nan_mask)
        X_mat[nan_r, nan_c] = medians[nan_c]

    y: Optional[np.ndarray] = None
    label_names: Optional[List[str]] = None
    if detected_label_col is not None:
        unique_labels = sorted(set(y_raw))
        label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        y = np.asarray([label_map[v] for v in y_raw], dtype=int)
        label_names = unique_labels

    feature_names = [headers[i] for i in feature_indices]
    default_c = int(len(label_names)) if label_names and len(label_names) >= 2 else 3

    return {
        "id": "uploaded",
        "name": "Dữ liệu tải lên",
        "description": f"{n_rows} mẫu × {len(feature_indices)} thuộc tính",
        "X": X_mat,
        "y": y,
        "feature_names": feature_names,
        "all_headers": headers,
        "label_column": detected_label_col,
        "label_names": label_names,
        "excluded_columns": [headers[i] for i in excluded_id_cols],
        "imputed_count": imputed_count,
        "dropped_rows": dropped_rows,
        "n_samples": int(X_mat.shape[0]),
        "n_features": int(X_mat.shape[1]),
        "default_c": default_c,
        "recommended_params": {"m": 2.0, "m_L": 1.2, "m_U": 5.0, "alpha": 1.0},
    }


def summarize_dataset(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Thống kê chất lượng & đặc trưng dữ liệu."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X phải là ma trận 2 chiều khác rỗng.")

    n_samples, n_features = X_arr.shape
    names = feature_names if feature_names and len(feature_names) == n_features else [
        f"Feature_{i + 1}" for i in range(n_features)
    ]

    stds = np.std(X_arr, axis=0)
    constant_features = [names[i] for i in range(n_features) if np.isclose(stds[i], 0.0)]
    n_unique_rows = int(len(np.unique(np.round(X_arr, 10), axis=0)))

    summary: Dict[str, Any] = {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "duplicate_rows": int(n_samples - n_unique_rows),
        "constant_features": constant_features,
        "feature_mins": np.round(np.min(X_arr, axis=0), 4).tolist(),
        "feature_maxs": np.round(np.max(X_arr, axis=0), 4).tolist(),
        "feature_means": np.round(np.mean(X_arr, axis=0), 4).tolist(),
        "feature_stds": np.round(stds, 4).tolist(),
        "has_labels": y is not None,
        "n_classes": None,
        "class_counts": None,
    }

    if y is not None:
        y_arr = np.asarray(y)
        classes, counts = np.unique(y_arr, return_counts=True)
        summary["n_classes"] = int(len(classes))
        summary["class_counts"] = {str(c): int(cnt) for c, cnt in zip(classes, counts)}

    return summary
