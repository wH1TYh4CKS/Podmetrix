"""Vision backend contract shared by local and cloud implementations."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable


class BackendError(Exception):
    """Raised when a backend is unreachable or returns an error."""


@runtime_checkable
class VisionBackend(Protocol):
    def score(self, frames: list[bytes], transcript: str, criteria: str = "") -> float:
        """Return an interest score in [0, 1] for the given frames + context.

        *criteria* describes what the active profile is hunting for; empty means
        generic highlight scoring.
        """
        ...

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        """Return the model's raw text completion for a single text prompt.

        Transport only — the highlight-picking prompt itself lives in
        ``analyzer/highlights.py``. Used by the transcript engine (one call per
        video) as opposed to per-scene vision ``score``.
        """
        ...


_INTEREST_RE = re.compile(r'"interest"\s*:\s*(-?\d+(?:\.\d+)?)')


def parse_interest(text: str) -> float:
    """Extract the first ``{"interest": <num>}`` value from *text*, clamped 0..1."""
    m = _INTEREST_RE.search(text)
    if not m:
        raise BackendError(f"no interest score in reply: {text[:120]!r}")
    return max(0.0, min(1.0, float(m.group(1))))


_SYSTEM = (
    "You are a video highlight scorer. Reply with ONLY a JSON object: "
    '{"interest": <float 0..1>} where 1 = a perfect match and 0 = irrelevant.'
)


def build_scoring_prompt(transcript: str, criteria: str = "") -> tuple[str, str]:
    """Return ``(system, user)`` text for scoring one moment.

    *criteria* is the profile's description of what to clip (e.g. "multi-kills,
    clutch plays, funny team wipes"). When empty, falls back to generic
    highlight scoring so old callers keep working.
    """
    if criteria.strip():
        target = (
            "Score this video moment for a highlight reel.\n"
            f"TARGET — the editor wants clips matching: {criteria.strip()}\n"
            "Rate how well THIS moment matches the target, using the frames "
            "and transcript. A moment unrelated to the target scores near 0."
        )
    else:
        target = (
            "Score this video moment for a highlight reel.\n"
            "Rate how interesting/highlight-worthy this moment is, using the "
            "frames and transcript."
        )
    calibration = (
        "Be strict — most footage is ordinary. Only score above 0.6 if the "
        "frames show the target actually happening on screen right now (combat, "
        "a named event, a clear payoff), not just movement, travel, menus, or "
        "generic exploration. Score below 0.3 when nothing target-relevant is "
        "visible even if the scene looks busy."
    )
    user = (
        f"{target}\n{calibration}\n\n"
        'Reply with ONLY JSON: {"interest": <float 0..1>}\n\n'
        f"Transcript: {transcript}"
    )
    return _SYSTEM, user
