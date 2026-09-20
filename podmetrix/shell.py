"""Native desktop shell: run the FastAPI server + open a pywebview window."""

from __future__ import annotations

import contextlib
import socket
import threading
import time

import uvicorn

from podmetrix.const import APP_NAME
from podmetrix.ui.server import app


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ServerHandle:
    def __init__(self, server: uvicorn.Server, thread: threading.Thread, port: int):
        self._server = server
        self._thread = thread
        self.port = port

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


def start_server(port: int | None = None) -> ServerHandle:
    """Start uvicorn in a background thread; return a handle once it serves."""
    port = port or _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    # wait until the socket accepts connections
    for _ in range(100):
        if server.started:
            break
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        time.sleep(0.05)
    return ServerHandle(server, thread, port)


def main() -> None:  # pragma: no cover - opens a real window
    import webview

    handle = start_server()
    url = f"http://127.0.0.1:{handle.port}/"
    window = webview.create_window(APP_NAME, url, width=1440, height=900, min_size=(1180, 720))
    try:
        webview.start()
    finally:
        handle.stop()
