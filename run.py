"""Entry point to launch the MC-FCM Clustering Demo web application."""

import argparse
import threading
import time
import webbrowser

from modules.module3_web_ui.server import start_server


def main() -> None:
    parser = argparse.ArgumentParser(description="MC-FCM Clustering Demo Software")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default: 8050)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser")
    args = parser.parse_args()

    if not args.no_browser:
        def _open():
            time.sleep(0.8)
            webbrowser.open(f"http://{args.host}:{args.port}")
        threading.Thread(target=_open, daemon=True).start()

    start_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
