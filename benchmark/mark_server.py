"""Local web app for hand-marking a slice: watch, press a key, type, save.

Marking is the one input the truth harness cannot generate, and until now the
only way to produce it was to keep a video player and a text editor side by
side and copy timecodes between them by hand. That friction is why
`marks-vod-a.txt` sat empty for nine days. This removes it: one key
captures the timestamp and pauses, you type what happened, and the file is
written in the format `marks.py` already parses.

Runs on localhost with nothing but the standard library, because the box has
no egress and the whole point is that captures never leave it.

    python -m benchmark.mark_server \\
        --video /path/to/slice1-20-30.mp4 \\
        --offset 1200 --slice 20:00-30:00

Then open the printed URL. Under VS Code Remote the port is forwarded
automatically, so it works in Simple Browser or a normal browser.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from benchmark.marks import MarkFormatError, load_marks, parse_timecode
from benchmark.mark_writer import write_slice_marks
from benchmark.suggestions import load_suggestions, review_report

APP_HTML = Path(__file__).with_name("mark_app.html")
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
CHUNK = 1 << 20


def parse_slice(text: str) -> tuple[float, float]:
    """`20:00-30:00` -> (1200.0, 1800.0)."""
    if "-" not in text:
        raise ValueError(f"want START-END, got {text!r}")
    start, end = (parse_timecode(part.strip()) for part in text.split("-", 1))
    if end <= start:
        raise ValueError(f"slice ends before it starts: {text!r}")
    return start, end


def marks_in_slice(path: Path, start: float, end: float) -> list[dict]:
    """Marks already recorded for this slice, so a session can be resumed."""
    try:
        marked = load_marks(path)
    except (MarkFormatError, OSError):
        return []
    return [
        {"start": m.start, "end": m.end, "note": m.note}
        for m in marked.marks
        if m.end > start and m.start < end
    ]


def _byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Parse a Range header into inclusive offsets, or None for the whole file.

    Seeking a two-hour video in a browser is entirely range requests, so a
    server without this looks like a player whose scrub bar does nothing.
    """
    if not header:
        return None
    match = RANGE_RE.search(header)
    if not match:
        return None
    raw_start, raw_end = match.groups()
    if raw_start:
        start = int(raw_start)
        end = int(raw_end) if raw_end else size - 1
    else:  # suffix form: the last N bytes
        if not raw_end:
            return None
        start, end = max(0, size - int(raw_end)), size - 1
    if start >= size:
        return None
    return start, min(end, size - 1)


class MarkHandler(BaseHTTPRequestHandler):
    """Transport only — every decision about marks lives in mark_writer."""

    server_version = "PodmetrixMarker/1.0"
    # Keep-alive matters here: scrubbing a video is a burst of range requests,
    # and HTTP/1.0 would reopen a connection for every one of them. Safe only
    # because every response below sets an accurate Content-Length.
    protocol_version = "HTTP/1.1"
    config: dict = {}

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if "/video" not in (self.path or ""):
            super().log_message(fmt, *args)

    # -- routing ---------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        routes = {
            "/": self._send_app,
            "/api/config": self._send_config,
            "/video": self._send_video,
        }
        handler = routes.get(self.path.split("?")[0])
        if handler:
            handler()
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        routes = {"/api/session": self._save_session, "/api/marks": self._write_marks}
        handler = routes.get(self.path.split("?")[0])
        if not handler:
            self.send_error(404)
            return
        try:
            handler(self._read_json())
        except (ValueError, MarkFormatError, OSError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)

    # -- helpers ---------------------------------------------------------

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_app(self) -> None:
        body = APP_HTML.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_config(self) -> None:
        cfg = self.config
        self._send_json({
            "video_name": Path(cfg["video"]).name,
            "offset": cfg["offset"],
            "slice_start": cfg["slice_start"],
            "slice_end": cfg["slice_end"],
            "marks_file": str(cfg["marks"]),
            "marks": self._existing_marks(),
            "review": cfg["review"],
        })

    def _existing_marks(self) -> list[dict]:
        """Session sidecar first — it holds work not yet written to the file."""
        session = Path(self.config["session"])
        if session.exists():
            try:
                return json.loads(session.read_text()).get("marks", [])
            except (ValueError, OSError):
                pass
        # A fresh review session starts as the model's answer, unjudged. It is
        # seeded once: after the first autosave the sidecar carries the
        # verdicts, and re-seeding would silently discard them.
        existing = marks_in_slice(
            Path(self.config["marks"]),
            self.config["slice_start"],
            self.config["slice_end"],
        )
        return existing + list(self.config["suggestions"]) if self.config["review"] \
            else existing

    # -- video -----------------------------------------------------------

    def _send_video(self) -> None:
        path = Path(self.config["video"])
        size = path.stat().st_size
        media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
        span = _byte_range(self.headers.get("Range"), size)
        start, end = span if span else (0, size - 1)

        self.send_response(206 if span else 200)
        self.send_header("Content-Type", media_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self._stream(path, start, end)

    def _stream(self, path: Path, start: int, end: int) -> None:
        remaining = end - start + 1
        with path.open("rb") as handle:
            handle.seek(start)
            while remaining > 0:
                block = handle.read(min(CHUNK, remaining))
                if not block:
                    return
                try:
                    self.wfile.write(block)
                except (BrokenPipeError, ConnectionResetError):
                    return  # the browser seeked away; not an error
                remaining -= len(block)

    # -- marks -----------------------------------------------------------

    def _save_session(self, payload: dict) -> None:
        """Autosave. Crash safety for work that cost real attention."""
        Path(self.config["session"]).write_text(
            json.dumps({"marks": payload.get("marks", [])}, indent=2)
        )
        self._send_json({"ok": True})

    def _write_marks(self, payload: dict) -> None:
        marks = payload.get("marks", [])
        if not marks:
            raise ValueError("nothing to write")
        keep = [m for m in marks if m.get("verdict") != "dropped"]
        if not keep:
            raise ValueError("every mark was dropped — nothing to write")
        result = write_slice_marks(
            self.config["marks"],
            self.config["slice_start"],
            self.config["slice_end"],
            keep,
        )
        extra = {}
        if self.config["review"]:
            report = review_report(marks)
            Path(self.config["report"]).write_text(json.dumps(report, indent=2))
            extra = {"review": report, "report_file": self.config["report"]}
        self._send_json({"ok": True, **result, **extra, **self._verify()})

    def _verify(self) -> dict:
        """Re-read through the real parser and report what the harness will see."""
        marked = load_marks(self.config["marks"])
        return {
            "total_marks": len(marked.marks),
            "orphans": len(marked.orphans()),
            "slices": len(marked.slices),
        }


def build_config(args: argparse.Namespace) -> dict:
    start, end = parse_slice(args.slice)
    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        raise SystemExit(f"video not found: {video}")
    offset = args.offset if args.offset is not None else start
    return {
        "video": str(video),
        "offset": float(offset),
        "slice_start": start,
        "slice_end": end,
        "marks": str(Path(args.marks).expanduser().resolve()),
        "session": str(Path(args.session).expanduser().resolve()),
        "suggestions": (load_suggestions(args.suggestions, start, end)
                        if args.suggestions else []),
        "review": bool(args.suggestions),
        "report": (str(Path(args.marks).expanduser().resolve()) + ".review.json"
                   if args.suggestions else None),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, help="the slice extract to watch")
    ap.add_argument("--marks", default="benchmark/marks-vod-a.txt")
    ap.add_argument("--slice", required=True, help="e.g. 20:00-30:00")
    ap.add_argument("--offset", type=float, default=None,
                    help="VOD seconds at the extract's t=0 (default: slice start)")
    ap.add_argument("--suggestions", default=None,
                    help="event_index JSONL to review instead of marking blind. "
                         "NOTE: marks written this way are NOT ground truth — "
                         "you have seen the model's answer, so they measure "
                         "acceptance, not recall.")
    ap.add_argument("--session", default=None,
                    help="autosave sidecar (default: alongside the marks file)")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--open", action="store_true", help="launch a browser")
    args = ap.parse_args(argv)
    if args.session is None:
        # Per slice, not per marks file. One shared sidecar meant opening
        # slice 2 resumed slice 1's work into it — 114 marks silently
        # transplanted onto footage they do not describe.
        args.session = f"{args.marks}.{args.slice.replace(':', '')}.session.json"

    MarkHandler.config = build_config(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), MarkHandler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"marking {Path(args.video).name}  slice {args.slice}")
    print(f"writes to {MarkHandler.config['marks']}")
    print(f"open {url}   (ctrl-c to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
