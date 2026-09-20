"""The naive baseline prompt that P0a measures the real engine against.

Architecture doc A1/Q1: baseline = "summarize this transcript and give me
timestamped highlights", same model, same videos. Naive by design — a
copycat's first attempt at the feature in one prompt. The dedicated
engine `pick_highlights` must beat this measurably, or the claim that
the prompt+orchestration is a quality core fails the gate.

Runs through the same parse (`parse_highlights`) so the comparison is
exactly prompt-vs-prompt, not parser-vs-parser.
"""

from __future__ import annotations

from podmetrix.analyzer.highlights import (
    SINGLE_SHOT_MAX_CHARS,
    WINDOW_CHARS,
    _window_chunks,
    should_chunk,
)
from podmetrix.analyzer.transcript import TranscriptCue


def build_baseline_prompt(
    cues: list[TranscriptCue],
    duration: float,
    name: str,
    criteria: str = "",
) -> str:
    """One-shot naive prompt: summarize and hand back timestamped highlights.

    Deliberately weaker than the real engine's prompt: no editor persona, no
    title/chapter/short planning, no per-window orchestration. It must emit
    the same JSON shape so the same parser and metrics apply. When *criteria*
    is set it is embedded verbatim so both engines answer the same brief —
    otherwise the measured "lift" would include the criteria instruction
    itself, not the engine.
    """
    lines = "\n".join(f"[{int(c.start)}-{int(c.end)}] {c.text}" for c in cues)
    dur = int(duration)
    target = (
        f"\nThe editor wants highlights matching: {criteria.strip()}. "
        "Favour moments that fit this; skip ones that do not.\n"
        if criteria.strip()
        else ""
    )
    return f"""You are a helpful assistant. Here is a timestamped transcript \
(seconds) of the video "{name}" ({dur}s). Summarize it briefly, then list \
the most interesting moments that a viewer would want to clip as highlights.
{target}
Reply with ONLY this JSON:
{{
  "video_title": "a title",
  "game": null,
  "description": "a short description",
  "chapters": [],
  "highlights": [{{"start": s1, "end": s2, "title": "a name", "reason": "why"}}],
  "short": null,
  "thumbnail_prompt": ""
}}
Rules: 3-6 highlights, each 30-180s, start<end<={dur}. Valid JSON only.

TRANSCRIPT:
{lines}"""


def build_baseline_shortlist_prompt(
    picks: list[dict],
    duration: float,
    name: str,
    criteria: str = "",
) -> str:
    """Naive "pick the best of these" prompt over a windowed baseline's union.

    A windowed baseline emits 3-6 highlights PER window, so a long video
    hands back several times the engine's pick count. Precision is
    matches/picks with each human mark usable once, so extra picks lower the
    baseline's score mechanically — the measured lift would then come from
    pick volume, not from method (review B1). This second call restores the
    same output cardinality (3-6 for the whole video) while staying naive:
    one dumb prompt over a flat list, no candidate scoring, no chapters, no
    ranking rubric.
    """
    lines = "\n".join(
        f"[{int(p['start'])}-{int(p['end'])}] {p.get('title', '')}" for p in picks
    )
    target = (
        f"\nThe editor wants highlights matching: {criteria.strip()}. "
        "Favour moments that fit this; skip ones that do not.\n"
        if criteria.strip()
        else ""
    )
    dur = int(duration)
    return f"""You are a helpful assistant. Here is a list of candidate moments \
(seconds) from the video "{name}" ({dur}s). Keep only the most interesting \
ones a viewer would want to clip.
{target}
Reply with ONLY this JSON:
{{
  "highlights": [{{"start": s1, "end": s2, "title": "a name", "reason": "why"}}]
}}
Rules: 3-6 highlights total, each 30-180s, start<end<={dur}. Valid JSON only.

MOMENTS:
{lines}"""


def _row_of(h: dict) -> dict | None:
    """One naive highlight row as floats, or None when the model garbled it."""
    if not isinstance(h, dict):
        return None
    try:
        start = float(h["start"])
        end = float(h["end"]) if h.get("end") is not None else start
    except (KeyError, TypeError, ValueError):
        return None
    return {"start": start, "end": end, "title": str(h.get("title", ""))}


def _naive_highlights(backend, prompt: str, attempts: int) -> list[dict]:
    """One naive call's highlight rows; a reply of the wrong shape is retried.

    The engine retries a window whose reply carries no list (review C1); the
    baseline must get exactly the same number of chances, or part of the
    measured lift is just the engine being allowed to ask twice. Exhausting
    the retries raises — a baseline that answered nothing must fail its video,
    never score zero picks, which would read as the engine winning.
    """
    from podmetrix.analyzer.highlights import _chat_json, has_key_list

    data = _chat_json(backend, prompt, attempts, valid=has_key_list("highlights"))
    return _highlights_of(data)


def _naive_window_highlights(backend, prompt: str, attempts: int) -> list[dict]:
    """Per-window naive rows, empty when that window failed outright.

    Tolerant on purpose and only here: the engine drops a failed window and
    keeps going, so the baseline does too. A whole video is still judged on
    what survives, and the shortlist call after it is strict.
    """
    try:
        return _naive_highlights(backend, prompt, attempts)
    except RuntimeError:
        return []


def _highlights_of(data: dict) -> list[dict]:
    """Pull the usable highlight rows out of a naive reply, shape-guarded.

    Unparseable rows are dropped rather than raised: the same thing happens
    to the engine's rows (`_validate_highlights`), and a garbled row must not
    kill a video mid-benchmark.
    """
    rows = data.get("highlights")
    if not isinstance(rows, list):
        return []
    return [r for r in (_row_of(h) for h in rows) if r is not None]


def baseline_picks_for(
    cues: list[TranscriptCue],
    backend,
    duration: float,
    name: str,
    criteria: str = "",
    attempts: int = 3,
) -> list[dict]:
    """Run the naive baseline under the SAME context budget as the engine.

    When the transcript fits one call, this is a single naive prompt. When it
    does not (the ≥2h video), the naive prompt is applied per window and the
    per-window highlights are unioned, then cut back to 3-6 by one more naive
    call — same context budget AND same output cardinality as the engine,
    still without any of its orchestration. Without the budget match the long
    video would be truncated; without the cardinality match the lift would be
    an artifact of pick count (review B1).
    """
    if not should_chunk(cues, SINGLE_SHOT_MAX_CHARS):
        prompt = build_baseline_prompt(cues, duration, name, criteria)
        return _naive_highlights(backend, prompt, attempts)

    union: list[dict] = []
    for window in _window_chunks(cues, WINDOW_CHARS):
        prompt = build_baseline_prompt(window, duration, name, criteria)
        union.extend(_naive_window_highlights(backend, prompt, attempts))
    if not union:
        return []
    shortlist = build_baseline_shortlist_prompt(union, duration, name, criteria)
    return _naive_highlights(backend, shortlist, attempts)