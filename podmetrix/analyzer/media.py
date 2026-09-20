"""Media probing — facts about the file itself, not about its transcript."""

from __future__ import annotations

import subprocess


def media_duration(path: str, timeout: float = 30) -> float | None:
    """Container duration in seconds via ffprobe; None when it cannot be read.

    The transcript's last cue is not the video's end: VAD trims silence, so a
    recording whose talking stops early ends its cue list there. Scoring
    against that tells the model the rest of the video does not exist.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=timeout,
        )
        return float(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
