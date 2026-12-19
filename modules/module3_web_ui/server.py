"""
Module 3: Web Server & REST API tích hợp Module 1 (Thuật toán) và Module 2 (Dữ liệu & Đánh giá).
"""

from __future__ import annotations

import json
import mimetypes
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from modules.module1_algorithm import (
    compute_fuzzification_coefficients,
    initialize_centroids,
    normalize_data,
    project_to_2d,
    run_fcm,
    run_mcfcm,
)
from modules.module2_data_eval import (
    align_and_compare_labels,
    evaluate_clustering,
    list_builtin_datasets,
    load_builtin_dataset,
    parse_csv_text,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _round_list(arr: np.ndarray, decimals: int = 6) -> List[Any]:
    return np.round(arr, decimals).tolist()


def _serialize_run(
    run_res: Dict[str, Any],
    X_eval: np.ndarray,
    true_labels: Optional[np.ndarray],
    centroids_2d: np.ndarray,
) -> Dict[str, Any]:
    metrics = evaluate_clustering(X_eval, run_res["labels"], true_labels)
    n_clusters = run_res["centroids"].shape[0]
    cluster_sizes = [int(np.sum(run_res["labels"] == k)) for k in range(n_clusters)]

    return {
        "algorithm": run_res["algorithm"],
        "iterations": int(run_res["iterations"]),
        "converged": bool(run_res["converged"]),
        "final_objective": round(float(run_res["final_objective"]), 6),
        "objective_history": [round(float(v), 6) for v in run_res["objective_history"]],
        "shift_history": [round(float(v), 6) for v in run_res["shift_history"]],
        "labels": run_res["labels"].tolist(),
        "cluster_sizes": cluster_sizes,
        "centroids": _round_list(run_res["centroids"], 5),
        "centroids_2d": _round_list(centroids_2d, 5),
        "membership": _round_list(run_res["membership"], 4),
        "m_values": _round_list(run_res["m_values"], 4),
        "delta_star": (
            _round_list(run_res["delta_star"], 4)
            if run_res.get("delta_star") is not None
            else None
        ),
        "metrics": {
            k: (round(float(v), 4) if v is not None else None)
            for k, v in metrics.items()
        },
    }


def handle_cluster_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    raw_X = payload.get("X")
    if not raw_X or not isinstance(raw_X, list):
        raise ValueError("Thiếu dữ liệu đầu vào X.")

    X_raw = np.asarray(raw_X, dtype=float)
    if X_raw.ndim != 2 or X_raw.shape[0] < 2:
        raise ValueError("Dữ liệu X phải là ma trận 2 chiều có ít nhất 2 điểm.")

    raw_y = payload.get("y")
    true_labels = np.asarray(raw_y, dtype=int) if raw_y is not None and len(raw_y) == len(X_raw) else None

    n_clusters = int(payload.get("n_clusters", 3))
    mode = str(payload.get("mode", "compare"))
    norm_mode = str(payload.get("normalization", "none"))
    init_method = str(payload.get("init_method", "kmeans++"))
    seed_val = payload.get("seed", 42)
    seed = int(seed_val) if seed_val is not None and str(seed_val).strip() != "" else None
    epsilon = float(payload.get("epsilon", 1e-5))
    max_iter = int(payload.get("max_iter", 500))

    m_fixed = float(payload.get("m", 2.0))
    m_L = float(payload.get("m_L", 1.5))
    m_U = float(payload.get("m_U", 4.5))
    alpha = float(payload.get("alpha", 1.0))
    custom_m = payload.get("custom_m")

    X, _ = normalize_data(X_raw, mode=norm_mode)
    init_V = initialize_centroids(X, n_clusters, method=init_method, seed=seed)

    fcm_res = None
    mcfcm_res = None
    centroids_to_project: List[np.ndarray] = []

    if mode in ("fcm", "compare"):
        fcm_res = run_fcm(
            X=X,
            n_clusters=n_clusters,
            m=m_fixed,
            epsilon=epsilon,
            max_iter=max_iter,
            init_centroids=init_V,
        )
        centroids_to_project.append(fcm_res["centroids"])

    if mode in ("mcfcm", "compare"):
        mcfcm_res = run_mcfcm(
            X=X,
            n_clusters=n_clusters,
            m_L=m_L,
            m_U=m_U,
            alpha=alpha,
            custom_m=custom_m,
            epsilon=epsilon,
            max_iter=max_iter,
            init_centroids=init_V,
        )
        centroids_to_project.append(mcfcm_res["centroids"])

    X_2d, proj_centroids, explained_var = project_to_2d(X, centroids_to_project)

    response: Dict[str, Any] = {
        "mode": mode,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_clusters": n_clusters,
        "normalization": norm_mode,
        "points_2d": _round_list(X_2d, 5),
        "pca_explained_variance": [round(v, 4) for v in explained_var],
        "has_labels": true_labels is not None,
        "true_labels": true_labels.tolist() if true_labels is not None else None,
    }

    idx = 0
    if fcm_res is not None:
        response["fcm"] = _serialize_run(fcm_res, X, true_labels, proj_centroids[idx])
        idx += 1
    if mcfcm_res is not None:
        response["mcfcm"] = _serialize_run(mcfcm_res, X, true_labels, proj_centroids[idx])
        idx += 1

    if fcm_res is not None and mcfcm_res is not None:
        response["comparison"] = align_and_compare_labels(
            fcm_res["labels"], mcfcm_res["labels"], n_clusters
        )

    return response


def handle_preview_m_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    X_raw = np.asarray(payload["X"], dtype=float)
    norm_mode = str(payload.get("normalization", "none"))
    X, _ = normalize_data(X_raw, mode=norm_mode)
    n_clusters = int(payload.get("n_clusters", 3))
    m_L = float(payload.get("m_L", 1.5))
    m_U = float(payload.get("m_U", 4.5))
    alpha = float(payload.get("alpha", 1.0))
    m_vals, delta_star = compute_fuzzification_coefficients(X, n_clusters, m_L, m_U, alpha)
    return {
        "m_values": _round_list(m_vals, 4),
        "delta_star": _round_list(delta_star, 4),
        "min_m": round(float(np.min(m_vals)), 4),
        "max_m": round(float(np.max(m_vals)), 4),
        "mean_m": round(float(np.mean(m_vals)), 4),
    }


class MCFCMRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        print(f"[MC-FCM Server] {self.address_string()} - {format % args}")

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/health":
                self._send_json(200, {"status": "ok"})
                return

            if path == "/api/datasets":
                self._send_json(200, {"datasets": list_builtin_datasets()})
                return

            if path.startswith("/api/datasets/"):
                ds_id = path.split("/api/datasets/", 1)[1].strip("/")
                ds = load_builtin_dataset(ds_id)
                self._send_json(200, {
                    "id": ds["id"],
                    "name": ds["name"],
                    "description": ds["description"],
                    "X": _round_list(ds["X"], 5),
                    "y": ds["y"].tolist() if ds["y"] is not None else None,
                    "feature_names": ds["feature_names"],
                    "default_c": ds["default_c"],
                    "recommended_params": ds["recommended_params"],
                })
                return

            rel_path = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (STATIC_DIR / rel_path).resolve()
            if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.is_file():
                self.send_error(404, "Not Found")
                return

            content_type, _ = mimetypes.guess_type(str(file_path))
            if content_type is None:
                content_type = "application/octet-stream"
            if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
                content_type += "; charset=utf-8"

            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            traceback.print_exc()
            self._send_json(400, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()

            if path == "/api/parse-csv":
                parsed_ds = parse_csv_text(
                    str(payload.get("text", "")),
                    has_header=payload.get("has_header"),
                    label_column=payload.get("label_column"),
                )
                self._send_json(200, {
                    "X": _round_list(parsed_ds["X"], 5),
                    "y": parsed_ds["y"].tolist() if parsed_ds["y"] is not None else None,
                    "feature_names": parsed_ds["feature_names"],
                    "all_headers": parsed_ds["all_headers"],
                    "label_column": parsed_ds["label_column"],
                    "label_names": parsed_ds["label_names"],
                    "n_samples": parsed_ds["n_samples"],
                    "n_features": parsed_ds["n_features"],
                })
                return

            if path == "/api/cluster":
                self._send_json(200, handle_cluster_request(payload))
                return

            if path == "/api/preview-m":
                self._send_json(200, handle_preview_m_request(payload))
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(400, {"error": str(exc)})


def start_server(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), MCFCMRequestHandler)
    print("=======================================================")
    print("  MC-FCM Clustering Demo đang chạy tại:")
    print(f"  http://{host}:{port}")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=======================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang tắt server...")
    finally:
        server.server_close()
