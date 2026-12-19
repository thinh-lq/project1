"""Kiểm thử độc lập cho Module 2 (không phụ thuộc Module 1 & Module 3)."""

import numpy as np

from modules.module2_data_eval import (
    align_and_compare_labels,
    evaluate_clustering,
    list_builtin_datasets,
    load_builtin_dataset,
    parse_csv_text,
)


def test_builtin_datasets():
    ds_list = list_builtin_datasets()
    assert len(ds_list) == 5
    iris = load_builtin_dataset("iris")
    assert iris["X"].shape == (150, 4)
    assert iris["y"].shape == (150,)
    print("[PASS][Module 2] test_builtin_datasets")


def test_csv_parser():
    csv_text = "x1,x2,label\n1.0,2.0,A\n1.2,1.9,A\n5.0,5.2,B\n5.1,4.9,B\n"
    parsed = parse_csv_text(csv_text)
    assert parsed["n_samples"] == 4
    assert parsed["n_features"] == 2
    assert parsed["y"] is not None
    print("[PASS][Module 2] test_csv_parser")


def test_metrics_and_alignment():
    X = np.array([
        [0.0, 0.0], [0.1, 0.2], [0.2, 0.0],
        [5.0, 5.0], [5.1, 5.2], [5.2, 5.0],
    ])
    y_true = np.array([0, 0, 0, 1, 1, 1])
    # Hoán vị nhãn cụm (1 thay vì 0) vẫn phải cho RI=1.0 và MA=1.0
    y_pred_perm = np.array([1, 1, 1, 0, 0, 0])
    metrics = evaluate_clustering(X, y_pred_perm, y_true)
    assert metrics["DB"] is not None and metrics["DB"] < 0.1
    assert metrics["ASWC"] is not None and metrics["ASWC"] > 10.0
    assert metrics["PBM"] is not None and metrics["PBM"] > 0.0
    assert np.isclose(metrics["RI"], 1.0)
    assert np.isclose(metrics["MA"], 1.0)

    comp = align_and_compare_labels(y_true, y_pred_perm, n_clusters=2)
    assert comp["changed_count"] == 0
    print("[PASS][Module 2] test_metrics_and_alignment")


if __name__ == "__main__":
    test_builtin_datasets()
    test_csv_parser()
    test_metrics_and_alignment()
    print("MODULE 2: ALL TESTS PASSED!")
