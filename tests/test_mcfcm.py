"""Kiểm thử tích hợp toàn hệ thống (Module 1 + Module 2 + Module 3)."""

import numpy as np

from modules.module1_algorithm import compute_fuzzification_coefficients, run_fcm, run_mcfcm
from modules.module2_data_eval import evaluate_clustering, load_builtin_dataset, parse_csv_text
from modules.module3_web_ui import handle_cluster_request


def test_integration_iris_benchmark():
    ds = load_builtin_dataset("iris")
    X, y = ds["X"], ds["y"]

    m_vals, delta_star = compute_fuzzification_coefficients(X, n_clusters=3, m_L=1.1, m_U=9.1, alpha=2.5)
    assert np.isclose(np.min(m_vals), 1.1) and np.isclose(np.max(m_vals), 9.1)

    fcm = run_fcm(X, n_clusters=3, m=2.0, seed=42)
    mcfcm = run_mcfcm(X, n_clusters=3, m_L=1.1, m_U=9.1, alpha=2.5, seed=42)
    assert fcm["converged"] and mcfcm["converged"]

    m_fcm = evaluate_clustering(X, fcm["labels"], y)
    m_mc = evaluate_clustering(X, mcfcm["labels"], y)
    assert m_fcm["MA"] > 0.85 and m_mc["MA"] > 0.88
    print("  IRIS FCM  :", {k: round(v, 4) for k, v in m_fcm.items()})
    print("  IRIS MCFCM:", {k: round(v, 4) for k, v in m_mc.items()})
    print("[PASS][Integration] test_integration_iris_benchmark")


def test_integration_csv_to_api():
    csv_text = "x1,x2,label\n1.0,1.2,A\n1.2,1.1,A\n1.1,1.3,A\n5.0,5.2,B\n5.2,5.1,B\n5.1,5.3,B\n"
    parsed = parse_csv_text(csv_text)
    resp = handle_cluster_request({
        "X": parsed["X"].tolist(),
        "y": parsed["y"].tolist(),
        "n_clusters": 2,
        "mode": "compare",
        "m": 2.0,
        "m_L": 1.2,
        "m_U": 4.0,
        "alpha": 1.0,
        "seed": 42,
    })
    assert "fcm" in resp and "mcfcm" in resp and "comparison" in resp
    print("[PASS][Integration] test_integration_csv_to_api")


if __name__ == "__main__":
    test_integration_iris_benchmark()
    test_integration_csv_to_api()
    print("ALL INTEGRATION TESTS PASSED!")
