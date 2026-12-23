"""Headless entry point: serve the web UI without a desktop window.

`python -m podmetrix` opens a native pywebview window and is the desktop path.
That needs a display, a GTK/Qt stack and a keychain — none of which exist in a
container. This entry runs the same FastAPI app under uvicorn and leaves the
browser to the user.
"""

from __future__ import annotations

import argparse

import uvicorn

from podmetrix.ui.server import app, enable_demo

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="podmetrix-serve", description="Run the Podmetrix web UI headlessly."
    )
    p.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"bind address (default {DEFAULT_HOST}; use 0.0.0.0 in a container)",
    )
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}")
    p.add_argument(
        "--demo",
        action="store_true",
        help="open the page on a bundled sample result; no model or GPU is used",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.demo:
        enable_demo()
        print("Demo: bundled sample clip with a hand-written index. No model is running.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
