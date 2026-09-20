"""Companion CLI: mark ground-truth picks BEFORE the engine runs.

Guards the protocol's one non-negotiable: human marks exist before any
model output is seen (architecture doc A1). Reads a video list, prints
each name, and writes `truth.json` from the marks you enter.

Usage:
    python -m benchmark.mark_truth videos.json --output truth.json

videos.json: [{"file": "/path/to/v.mp4"},
              {"file": "/path/to/long.mp4"}]
or a richer file with human_picks already filled (merge/review).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_mark_line(line: str) -> tuple[float, float, str] | None:
    """Parse one 'START-END NOTE' or 'START END [note]' line into seconds."""
    tokens = line.replace(",", " ").split()
    if not tokens:
        return None
    head = tokens[0]
    if "-" in head and ":" not in head:
        try:
            start, end = float(head.split("-", 1)[0]), float(head.split("-", 1)[1])
        except ValueError:
            return None
        note = " ".join(tokens[1:])
    elif len(tokens) >= 2:
        try:
            start, end = float(tokens[0]), float(tokens[1])
        except ValueError:
            return None
        note = " ".join(tokens[2:])
    else:
        return None
    if start >= end or start < 0:
        return None
    return start, end, note


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="JSON list of video file paths")
    ap.add_argument("--output", default="benchmark/truth.json")
    args = ap.parse_args(argv)

    videos = json.loads(Path(args.input).read_text())
    if isinstance(videos, dict):
        videos = videos["videos"]

    out: list[dict] = []
    for v in videos:
        file = v["file"]
        name = Path(file).stem
        existing = v.get("human_picks", [])
        print(f"\n=== {name} ===")
        print("Enter marks as  START-END NOTE  per line; blank line = done.")
        for m in existing:
            print(f"(kept existing: {m['start']}-{m['end']} {m.get('note', '')})")
        picks = list(existing)
        while True:
            line = input("mark> ").strip()
            if not line:
                break
            mark = _parse_mark_line(line)
            if mark is None:
                print("bad mark — want: START-END NOTE or START END [note]")
                continue
            start, end, note = mark
            picks.append({"start": start, "end": end, "note": note})
        out.append({"file": v["file"], "human_picks": picks})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"videos": out}, indent=2))
    print(f"\nwrote {args.output} ({len(videos)} videos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())