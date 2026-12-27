"""CLI launcher for the Live Interactive Seed Brain Sandbox Viewer."""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from seed_brain.ui.server import create_app
from seed_brain.ui.session import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Seed Brain Interactive Sandbox UI.")
    parser.add_argument("--preset", type=str, default="stage6_local", help="Preset ID (stage6_local, stage5_local, stage4_local, stage4_kaggle)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--open", action="store_true", help="Open web browser automatically")
    args = parser.parse_args()

    app = create_app(default_preset=args.preset, repo_root=REPO_ROOT, device=args.device)
    url = f"http://{args.host}:{args.port}"
    print(f"Seed Brain Live Sandbox UI running at {url} (preset={args.preset})", flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
