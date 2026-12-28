"""Kiểm thử độc lập cho Module 3 (Web Server, REST API & Frontend static files)."""

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

from modules.module3_web_ui.server import MCFCMRequestHandler


def test_http_endpoints():
    srv = ThreadingHTTPServer(("127.0.0.1", 18051), MCFCMRequestHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.25)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. Static UI
        html = opener.open("http://127.0.0.1:18051/").read().decode("utf-8")
        assert "MC-FCM Studio" in html

        # 2. Health & Datasets
        health = json.loads(opener.open("http://127.0.0.1:18051/api/health").read().decode("utf-8"))
        assert health["status"] == "ok"

        ds = json.loads(opener.open("http://127.0.0.1:18051/api/datasets").read().decode("utf-8"))
        assert len(ds["datasets"]) >= 5

        iris = json.loads(opener.open("http://127.0.0.1:18051/api/datasets/iris").read().decode("utf-8"))
        req = urllib.request.Request(
            "http://127.0.0.1:18051/api/cluster",
            data=json.dumps({
                "X": iris["X"],
                "y": iris["y"],
                "n_clusters": 3,
                "mode": "compare",
                "m": 2.0,
                "m_L": 1.1,
                "m_U": 9.1,
                "alpha": 2.5,
                "seed": 42,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        res = json.loads(opener.open(req).read().decode("utf-8"))
        assert res["fcm"]["converged"] and res["mcfcm"]["converged"]
        assert "comparison" in res
        print("[PASS][Module 3] test_http_endpoints (changed:", res["comparison"]["changed_count"], ")")
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    test_http_endpoints()
    print("MODULE 3: ALL TESTS PASSED!")
