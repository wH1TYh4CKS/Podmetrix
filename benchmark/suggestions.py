"""Model events -> marks a human can accept, edit or throw away.

The marking app's blind mode is the one that produces ground truth: marks
written before the model's output is visible cannot have anchored to it. This
module powers the *other* mode, which measures something different and closer
to the product — how much of an index survives contact with a real editor.

The two must never be confused. Recall scored against marks written in review
mode is not recall; it is agreement with a suggestion the human was already
looking at. `review_report` exists so the numbers that come out of a review
session are labelled as acceptance, not truth.
"""

from __future__ import annotations

import json
from pathlib import Path

VERDICTS = ("pending", "kept", "edited", "dropped")


def events_in_slice(rows: list[dict], start: float, end: float) -> list[dict]:
    """Index events inside a slice, as marks with their model text preserved.

    ``text0`` is the model's original wording. Keeping it next to the (possibly
    edited) note is what makes "the editor kept this but rewrote it" a
    measurable outcome rather than an invisible one.
    """
    found = []
    for row in rows:
        for event in row.get("events", []):
            at = event.get("at")
            if at is None or not (start <= float(at) < end):
                continue
            text = str(event.get("text", "")).strip()
            if not text:
                continue
            found.append({
                "start": float(at),
                "end": float(at),
                "note": text,
                "text0": text,
                "origin": "model",
                "verdict": "pending",
            })
    return sorted(found, key=lambda m: m["start"])


def load_suggestions(path: str | Path, start: float, end: float) -> list[dict]:
    """Suggestions for one slice, read from an event_index JSONL."""
    lines = Path(path).read_text().splitlines()
    return events_in_slice([json.loads(l) for l in lines if l.strip()], start, end)


def review_report(marks: list[dict]) -> dict:
    """Acceptance counts for one review session.

    Deliberately not called 'recall'. The denominator here is what the model
    said, not what happened.
    """
    model = [m for m in marks if m.get("origin") == "model"]
    counts = {v: sum(1 for m in model if m.get("verdict") == v) for v in VERDICTS}
    judged = counts["kept"] + counts["edited"] + counts["dropped"]
    return {
        "suggested": len(model),
        **counts,
        "added_by_human": sum(1 for m in marks if m.get("origin") != "model"),
        "acceptance": (counts["kept"] + counts["edited"]) / judged if judged else 0.0,
        "verbatim": counts["kept"] / judged if judged else 0.0,
    }
