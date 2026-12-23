"""Bookmark model for clip highlights."""

from pydantic import BaseModel


class Bookmark(BaseModel):
    time: float
    title: str
    score: float
    kind: str = "ai"  # "ai" (detected) | "manual" (user-added) | "sample" (demo, hand-written)
    end: float | None = None  # highlight end (transcript engine); None = point marker
    reason: str = ""  # why this moment matters (transcript engine)


def select_reel(bookmarks, seconds: float = 60.0, clip: float = 6.0):
    """Pick highest-scored bookmarks until ~seconds of clips, chronological.

    Greedy by score, then re-sorted by time so the reel plays in order.
    """
    picked: list = []
    total = 0.0
    for b in sorted(bookmarks, key=lambda x: x.score, reverse=True):
        picked.append(b)
        total += clip
        if total >= seconds:
            break
    return sorted(picked, key=lambda x: x.time)
