"""
Bộ kiểm thử độc lập toàn diện cho Module 2 (`modules.module2_data_eval`).
Kiểm tra:
1. Đúng 6 bộ dữ liệu chuẩn quốc tế: 5 bộ UCI (IRIS, WINE, WDBC, ECOLI, HEART) + RUSPINI 1970.
2. Bộ đọc CSV nâng cao: UTF-8 BOM, comment '#', dấu ';'/Tab/khoảng trắng, loại cột ID/STT,
   nhận diện nhãn số ('target'), ép không nhãn (label_column=-1), và điền giá trị khuyết '?'.
3. Đối chiếu chính xác công thức toán học với ví dụ Hình 5 bài báo Vendramin et al. (2010)
   và đối chiếu sai số < 1e-10 với thư viện chuẩn quốc tế `scikit-learn`.
4. Kiểm tra độ đo mờ (PC, PE), so khớp nhãn cụm Hungarian và bầu chọn số cụm tối ưu k* trên Ruspini.
"""

from pathlib import Path
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    rand_score,
    silhouette_score,
)

from modules.module2_data_eval import (
    adjusted_rand_index,
    align_and_compare_labels,
    calinski_harabasz_index,
    davies_bouldin_index,
    evaluate_clustering,
    evaluate_extended_criteria,
    jaccard_index,
    list_builtin_datasets,
    load_builtin_dataset,
    parse_csv_text,
    partition_coefficient,
    partition_entropy,
    rand_index,
    rank_candidate_partitions,
    silhouette_width_criterion,
    summarize_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = PROJECT_ROOT / "sample_datasets"


def test_all_builtin_datasets_match_paper_specs():
    ds_list = list_builtin_datasets()
    assert len(ds_list) == 6

    expected_specs = {
        "iris": (150, 4, 3),
        "wine": (178, 13, 3),
        "wdbc": (569, 30, 2),
        "ecoli": (336, 7, 8),
        "heart": (303, 13, 2),
        "ruspini": (75, 2, 4),
    }
    for ds_id, (n_exp, d_exp, c_exp) in expected_specs.items():
        bundle = load_builtin_dataset(ds_id)
        X, y = bundle["X"], bundle["y"]
        assert X.shape == (n_exp, d_exp), f"{ds_id} shape mismatch: {X.shape}"
        assert np.all(np.isfinite(X)), f"{ds_id} contains NaN/Inf"
        assert y is not None and len(y) == n_exp
        assert len(np.unique(y)) == c_exp
        assert bundle["default_c"] == c_exp

        summary = summarize_dataset(X, y, bundle["feature_names"])
        assert summary["n_samples"] == n_exp and summary["n_classes"] == c_exp

    print("[PASS][Module 2] test_all_builtin_datasets_match_paper_specs (6 authentic datasets)")


def test_csv_parser_advanced_cases_and_sample_files():
    messy_csv = (
        "\ufeff# File xuat tu Excel co BOM va gia tri khuyet\n"
        "stt;feat_1;feat_2;target\n"
        "1;1.0;2.0;0\n"
        "2;1.2;?;0\n"
        "3;1.1;2.2;0\n"
        "4;5.0;5.2;1\n"
        "5;NA;5.0;1\n"
        "6;5.2;5.1;1\n"
    )
    parsed = parse_csv_text(messy_csv)
    assert parsed["n_samples"] == 6
    assert parsed["n_features"] == 2
    assert parsed["excluded_columns"] == ["stt"]
    assert parsed["label_column"] == 3
    assert parsed["imputed_count"] == 2
    assert np.all(np.isfinite(parsed["X"]))
    assert parsed["y"] is not None and len(np.unique(parsed["y"])) == 2

    parsed_no_lbl = parse_csv_text("x1,x2,y\n1,2,0\n3,4,1\n5,6,0\n", label_column=-1)
    assert parsed_no_lbl["y"] is None
    assert parsed_no_lbl["n_features"] == 3

    ecoli_csv = (SAMPLE_DIR / "ecoli_uci.csv").read_text(encoding="utf-8")
    p_ecoli = parse_csv_text(ecoli_csv)
    assert p_ecoli["X"].shape == (336, 7)
    assert "seq_name" in p_ecoli["excluded_columns"]
    assert len(p_ecoli["label_names"]) == 8

    heart_csv = (SAMPLE_DIR / "heart_uci_with_missing.csv").read_text(encoding="utf-8")
    p_heart = parse_csv_text(heart_csv)
    assert p_heart["X"].shape == (303, 13)
    assert p_heart["imputed_count"] == 6
    assert len(p_heart["label_names"]) == 2

    unlabeled_csv = (SAMPLE_DIR / "ruspini_unlabeled.csv").read_text(encoding="utf-8")
    p_rusp = parse_csv_text(unlabeled_csv)
    assert p_rusp["X"].shape == (75, 2)
    assert p_rusp["y"] is None

    print("[PASS][Module 2] test_csv_parser_advanced_cases_and_sample_files")


def test_vendramin_2010_fig5_and_sklearn_equivalence():
    r_true = [1, 1, 1, 1, 2, 2, 2, 2]
    q_pred = [2, 2, 2, 1, 1, 1, 3, 3]
    assert np.isclose(rand_index(r_true, q_pred), 19.0 / 28.0, atol=1e-12)
    assert np.isclose(jaccard_index(r_true, q_pred), 5.0 / 14.0, atol=1e-12)
    assert np.isclose(adjusted_rand_index(r_true, q_pred), adjusted_rand_score(r_true, q_pred), atol=1e-12)

    iris = load_builtin_dataset("iris")
    X, y_true = iris["X"], iris["y"]
    rng = np.random.default_rng(2026)
    y_pred = rng.integers(0, 3, size=len(y_true))

    assert np.isclose(davies_bouldin_index(X, y_pred), davies_bouldin_score(X, y_pred), atol=1e-10)
    assert np.isclose(silhouette_width_criterion(X, y_pred), silhouette_score(X, y_pred), atol=1e-10)
    assert np.isclose(calinski_harabasz_index(X, y_pred), calinski_harabasz_score(X, y_pred), atol=1e-10)
    assert np.isclose(rand_index(y_true, y_pred), rand_score(y_true, y_pred), atol=1e-10)
    assert np.isclose(adjusted_rand_index(y_true, y_pred), adjusted_rand_score(y_true, y_pred), atol=1e-10)

    X_list = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.0], [5.0, 5.0], [5.1, 5.2], [5.2, 5.0]]
    res = evaluate_clustering(X_list, [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])
    assert np.isclose(res["RI"], 1.0) and np.isclose(res["MA"], 1.0)

    print("[PASS][Module 2] test_vendramin_2010_fig5_and_sklearn_equivalence")


def test_fuzzy_indices_alignment_and_optimal_k_on_ruspini():
    U_crisp = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    U_uniform = np.full((3, 2), 0.5)
    assert np.isclose(partition_coefficient(U_crisp), 1.0)
    assert np.isclose(partition_entropy(U_crisp), 0.0)
    assert np.isclose(partition_coefficient(U_uniform), 0.5)
    assert np.isclose(partition_entropy(U_uniform), np.log(2.0))

    comp = align_and_compare_labels([0, 0, 2, 2], [2, 2, 0, 0], n_clusters=4)
    assert comp["changed_count"] == 0

    ruspini = load_builtin_dataset("ruspini")
    X_r, y_r = ruspini["X"], ruspini["y"]
    partitions = {
        2: np.where(y_r < 2, 0, 1),
        3: np.where(y_r == 3, 2, y_r),
        4: y_r,
    }
    ranking = rank_candidate_partitions(X_r, partitions)
    assert ranking["consensus_k"] == 4
    ext = evaluate_extended_criteria(X_r, y_r, y_r, membership=np.eye(4)[y_r])
    assert np.isclose(ext["SWC"], silhouette_score(X_r, y_r)) and np.isclose(ext["PC"], 1.0)

    print("[PASS][Module 2] test_fuzzy_indices_alignment_and_optimal_k_on_ruspini")


if __name__ == "__main__":
    test_all_builtin_datasets_match_paper_specs()
    test_csv_parser_advanced_cases_and_sample_files()
    test_vendramin_2010_fig5_and_sklearn_equivalence()
    test_fuzzy_indices_alignment_and_optimal_k_on_ruspini()
    print("MODULE 2: ALL TESTS PASSED!")
