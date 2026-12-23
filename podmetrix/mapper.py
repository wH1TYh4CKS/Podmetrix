"""Index rows -> timeline markers.

This is the v1 product path: Podmetrix **maps** a recording so its own creator
can scrub it with a map instead of hunting through it. Judging which moments
are good is a v2 concern, so nothing here filters, ranks or drops. Everything
the index saw reaches the timeline, dull stretches included — a marker saying
"walking, nothing happens" is what makes skipping it a decision rather than a
gamble.

Two levels, because the index carries two useful granularities:

* **event** (default) — one marker per thing that happened, at the second it
  happened. This is the jump-to layer, and the reason the event-list output
  shape was built at all.
* **stretch** — one marker per indexed span, carrying its label and its events
  as the description. The coarse chapter layer.

Nothing in this module talks to a model or the network. It reads a local index
file and writes a local marker file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from podmetrix.analyzer.bookmarks import Bookmark
from podmetrix.export import EXPORTERS

MAX_TITLE = 80

# A stretch the model failed to answer for is a hole in the map. It gets a
# marker anyway: an unlabelled minute the creator knows about costs a scrub, an
# unlabelled minute they do not know about costs the moment inside it.
UNREADABLE = "(no index for this stretch)"


def load_index(path: str | Path) -> list[dict]:
    """Rows of an event-index JSONL, in timeline order."""
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return sorted(rows, key=lambda r: r.get("start", 0.0))


def _title(text: str, fallback: str) -> str:
    """One line short enough to read off a timeline."""
    clean = " ".join(str(text or "").split())[:MAX_TITLE]
    return clean or fallback


def _score(row: dict) -> float:
    """Index rank (0-10) on the 0-1 scale the page and the exports use.

    Absent rank is 0, never a guess. Unscaled, a rank of 8 would show as 800%.
    """
    value = row.get("score")
    if not isinstance(value, (int, float)):
        return 0.0
    return min(max(float(value) / 10.0, 0.0), 1.0)


def stretch_bookmark(row: dict) -> Bookmark:
    """One indexed span -> one span marker carrying its events as the reason."""
    bullets = " • ".join(e["text"] for e in row.get("events") or [] if e.get("text"))
    return Bookmark(
        time=float(row["start"]),
        end=float(row["end"]),
        title=_title(row.get("label"), UNREADABLE),
        score=_score(row),
        reason=bullets,
    )


def event_bookmarks(row: dict) -> list[Bookmark]:
    """One indexed span -> a point marker per event inside it.

    An event whose time the model never gave lands at the start of its stretch:
    the stretch is the precision that was actually earned, and dropping the
    event would lose it entirely.
    """
    return [
        Bookmark(
            time=float(event["at"]) if event.get("at") is not None else float(row["start"]),
            title=_title(event.get("text"), UNREADABLE),
            score=_score(row),
            reason=_title(row.get("label"), ""),
        )
        for event in row.get("events") or []
        if str(event.get("text") or "").strip()
    ]


def _mapped_stretch(row: dict) -> list[Bookmark]:
    """Events of a stretch, or a single marker saying the stretch has none.

    An empty event list is a real answer ("nothing happens here") and a failed
    row is a hole; both have to appear, or the timeline goes quiet in exactly
    the places the creator most needs to know about.
    """
    events = event_bookmarks(row)
    return events or [stretch_bookmark(row)]


def shifted(marks: list[Bookmark], offset: float) -> list[Bookmark]:
    """Move every marker down the timeline by *offset* seconds.

    Editors do not all start a timeline at zero — Resolve's default start
    timecode is 01:00:00:00 — and a marker file written from zero lands before
    the first frame there, which imports as nothing at all rather than as an
    error.
    """
    if not offset:
        return marks
    return [
        bm.model_copy(update={
            "time": bm.time + offset,
            "end": None if bm.end is None else bm.end + offset,
        })
        for bm in marks
    ]


def bookmarks_from_index(rows: list[dict], level: str = "event",
                         offset: float = 0.0) -> list[Bookmark]:
    """Index rows -> markers, chronological. Nothing is filtered out."""
    if level == "stretch":
        marks = [stretch_bookmark(row) for row in rows]
    elif level == "event":
        marks = [bm for row in rows for bm in _mapped_stretch(row)]
    else:
        raise ValueError(f"unknown level: {level!r} (expected event | stretch)")
    return shifted(sorted(marks, key=lambda b: b.time), offset)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Turn a Podmetrix index into timeline markers for an NLE.")
    ap.add_argument("--index", required=True, help="event-index JSONL")
    ap.add_argument("--out", required=True, help="marker file to write")
    ap.add_argument("--format", choices=sorted(EXPORTERS), default="fcpxml",
                    help="fcpxml imports into Resolve and Final Cut; "
                         "premiere/csv/edl/youtube/json also available")
    ap.add_argument("--level", choices=["event", "stretch"], default="event",
                    help="a marker per event (default) or per indexed span")
    ap.add_argument("--fps", type=int, default=25,
                    help="timeline frame rate — must match the footage, or every "
                         "timecode's frame field is wrong")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="seconds to add to every marker; use 3600 for a Resolve "
                         "timeline starting at 01:00:00:00")
    args = ap.parse_args()

    rows = load_index(args.index)
    marks = bookmarks_from_index(rows, args.level, args.offset)
    Path(args.out).write_text(EXPORTERS[args.format](marks, args.fps))

    span = (marks[-1].time - marks[0].time) / 60 if marks else 0.0
    print(f"{len(rows)} indexed stretches -> {len(marks)} {args.level} markers "
          f"across {span:.0f} min -> {args.out} ({args.format})")


if __name__ == "__main__":
    main()
