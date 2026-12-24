"""Transcript-driven highlight picking — the product's core method.

One text-model call over the whole timestamped transcript returns the highlights,
chapters and report metadata; for transcripts too long for one call, a two-pass
windowed version (per-window candidates, then a final ranking pass) produces the
same shape. This is the quality core: model-agnostic prompt + orchestration.
The backend that runs the calls is BYO and swappable; the prompts are the
product's method.
"""

from __future__ import annotations

import json
import math
import os
import re

from podmetrix.analyzer.transcript import TranscriptCue

WINDOW_CHARS = int(os.environ.get("PODMETRIX_WINDOW_CHARS", "40000"))
SINGLE_SHOT_MAX_CHARS = 60_000
MAX_SECONDS = 100 * 3600  # a longer time is not a time in a recording


def build_highlight_prompt(
    cues: list[TranscriptCue], duration: float, name: str, criteria: str = ""
) -> str:
    """Build the single-shot highlight-picking prompt from a full transcript.

    *criteria* is the active profile's description of what to clip; when set it
    steers what counts as a highlight. Pure function — no I/O.
    """
    lines = "\n".join(f"[{int(c.start)}-{int(c.end)}] {c.text}" for c in cues)
    target = (
        f"\nThe editor wants highlights matching: {criteria.strip()}. "
        "Favour moments that fit this; skip ones that do not.\n"
        if criteria.strip()
        else ""
    )
    dur = int(duration)
    return f"""You are a YouTube editor. Below is a timestamped transcript (seconds) \
of a gameplay recording "{name}" ({dur}s long). It mixes the streamer's \
commentary and in-game dialogue.
{target}
Pick the best moments and metadata. Reply with ONLY this JSON:
{{
 "video_title": "catchy YouTube title",
 "game": "game name if identifiable else null",
 "description": "2-3 sentence video description",
 "chapters": [{{"t": seconds, "label": "..."}}],
 "highlights": [{{"start": s1, "end": s2, "title": "snake_case_name", "reason": "why it works"}}],
 "short": {{"start": s1, "end": s2, "title": "snake_case_name"}},
 "thumbnail_prompt": "vivid art prompt for an image model, no text in image"
}}
Rules: 3-6 highlights, each 30-180s, pad a few seconds around the moment, no \
overlaps, start<end<={dur}. Short = funniest 20-45s moment. Valid JSON only — \
never put unescaped double quotes inside a string value.

TRANSCRIPT:
{lines}"""


def parse_seconds(value) -> float | None:
    """A model's time value as seconds: 90, "90", "12:30" or "1:02:03".

    None if unusable: not a time, more than three colon parts, not a finite number,
    or more than 100 hours (not a time in a recording).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        parts = value.strip().split(":")
        if not value.strip() or len(parts) > 3:
            return None
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return None
        seconds = 0.0
        for n in nums:
            seconds = seconds * 60 + n
    elif isinstance(value, (int, float)):
        try:
            seconds = float(value)
        except OverflowError:
            return None
    else:
        return None
    return seconds if math.isfinite(seconds) and abs(seconds) <= MAX_SECONDS else None


_BARE_CLOCK = re.compile(r"(:\s*)(\d+(?::\d+)+)(?=\s*[,}\]])")


def _bare_clock_to_seconds(m: re.Match) -> str:
    """An unquoted ``1:30`` or ``1:02:03`` as a JSON number; ``null`` if unusable."""
    seconds = parse_seconds(m[2])
    return m[1] + ("null" if seconds is None else repr(seconds))


def _clean_items(items) -> list[dict]:
    """Keep items that carry a usable start; give them seconds and default text."""
    cleaned = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        start = parse_seconds(item.get("start"))
        if start is None or start < 0:
            continue
        end = parse_seconds(item.get("end"))
        cleaned.append({
            **item,
            "start": start,
            "end": end if end is not None and end > start else None,
        })
    return cleaned


def parse_highlights(text: str) -> dict:
    """Extract the JSON object from a model reply, tolerant of common slop.

    Strips trailing commas and converts bare ``MM:SS`` and ``H:MM:SS`` times to
    seconds before parsing; quoted ones are read by ``parse_seconds``. Raises ``ValueError`` when no JSON object is present.
    """
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    raw = re.sub(r",\s*([}\]])", r"\1", m.group(0))  # trailing commas
    raw = _BARE_CLOCK.sub(_bare_clock_to_seconds, raw)  # 1:30 or 1:02:03 -> seconds
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"reply JSON is not an object: {text[:120]!r}")
    # One cleanup for every transcript path: single shot, candidates and ranking.
    for key in ("highlights", "candidates"):
        if key in data:
            data[key] = _clean_items(data[key])
    return data


REPLY_SNIPPET_CHARS = 300


def _chat_json(backend, prompt: str, attempts: int = 3, valid=None) -> dict:
    """Call *backend* and parse JSON, retrying on unparseable replies.

    *valid* is an optional predicate on the parsed object; a reply that parses
    but fails it is retried like an unparseable one. Valid JSON of the wrong
    shape (``{}`` where a ``candidates`` list was asked for) is a model
    failure, not an answer, and silently accepting it loses the window.

    Raises ``RuntimeError`` when the model keeps returning unusable output.
    The last bad reply rides along in the message: without it a failure after
    several minutes of model time says only "unparseable", and the reason
    (thinking-mode preamble, truncation at max_tokens, an apology instead of
    JSON) can only be recovered by running the whole thing again.
    """
    last = ""
    for _ in range(attempts):
        last = backend.chat_text(prompt)  # backend errors propagate as-is
        try:
            data = parse_highlights(last)
        except (json.JSONDecodeError, ValueError):
            continue
        if valid is None or valid(data):
            return data
    raise RuntimeError(
        f"model returned unparseable highlights {attempts}x; "
        f"last reply ({len(last)} chars): {last[:REPLY_SNIPPET_CHARS]!r}"
    )


def has_key_list(key: str):
    """Predicate for `_chat_json`: reply carries *key* holding a list.

    An empty list is a real answer ("nothing in this window"); a missing key
    is not.
    """
    return lambda data: isinstance(data.get(key), list)


def pick_highlights(
    cues: list[TranscriptCue],
    backend,
    duration: float,
    name: str,
    criteria: str = "",
    attempts: int = 3,
) -> dict:
    """Run the highlight-picking call, retrying on unparseable JSON.

    *backend* must expose ``chat_text(prompt) -> str``. Raises ``RuntimeError``
    when the model returns unparseable output *attempts* times.
    """
    prompt = build_highlight_prompt(cues, duration, name, criteria)
    return _chat_json(backend, prompt, attempts)


def transcript_chars(cues: list[TranscriptCue]) -> int:
    """Total characters of the transcript block a single-shot prompt embeds."""
    return sum(len(c.text) + 12 for c in cues)  # +12: "[start-end] " frame


def should_chunk(cues: list[TranscriptCue], limit: int = SINGLE_SHOT_MAX_CHARS) -> bool:
    """True when the transcript would blow the single-shot budget.

    The measure is characters, not seconds — a 3-hour near-silent VOD is short,
    a 40-minute dense talk is not. *limit* approximates a 32k-token context and
    sits above ``WINDOW_CHARS``, so a transcript that only just crosses it
    splits into two useful windows rather than one full window plus a scrap.
    """
    return transcript_chars(cues) > limit


def _window_chunks(
    cues: list[TranscriptCue], window_chars: int | None = None
) -> list[list[TranscriptCue]]:
    """Split cues into windows that each fit under *window_chars*.

    A single cue longer than the window rides alone; cues are never split.
    ``None`` defers to the module constant (env-overridable) so a local box
    with a smaller context can bench without complicating the product path.
    """
    window_chars = window_chars or WINDOW_CHARS
    windows: list[list[TranscriptCue]] = []
    current: list[TranscriptCue] = []
    current_chars = 0
    for cue in cues:
        c = len(cue.text) + 12
        if current and current_chars + c > window_chars:
            windows.append(current)
            current = []
            current_chars = 0
        current.append(cue)
        current_chars += c
    if current:
        windows.append(current)
    return windows


def build_window_prompt(
    cues: list[TranscriptCue],
    duration: float,
    name: str,
    criteria: str = "",
    window_idx: int = 1,
    window_total: int = 1,
) -> str:
    """Candidate-finding prompt for one window of a long transcript.

    Same output schema as the single-shot prompt, without the final-shape
    fields (title/description/short/thumbnail are decided in the ranking
    pass). The model only lists moments worth clipping from this window.
    """
    lines = "\n".join(f"[{int(c.start)}-{int(c.end)}] {c.text}" for c in cues)
    target = (
        f"\nThe editor wants highlights matching: {criteria.strip()}. "
        "Favour moments that fit this; skip ones that do not.\n"
        if criteria.strip()
        else ""
    )
    dur = int(duration)
    return f"""You are a YouTube editor. Below is window {window_idx}/{window_total} \
of a timestamped transcript (seconds) of a gameplay recording "{name}" \
({dur}s long). It mixes the streamer's commentary and in-game dialogue.
{target}
This window is part of a longer video — list every moment in THIS window that \
could be a highlight of the whole video. Reply with ONLY this JSON:
{{
  "candidates": [{{"start": s1, "end": s2, "title": "snake_case_name", "reason": "why it works"}}]
}}
Rules: 1-5 candidates, each 30-180s, pad a few seconds around the moment, no \
overlaps, start<end<={dur}. Valid JSON only — never put unescaped double \
quotes inside a string value.

TRANSCRIPT WINDOW:
{lines}"""


def build_ranking_prompt(
    candidates: list[dict],
    duration: float,
    name: str,
    criteria: str = "",
) -> str:
    """Final ranking pass: pick the best highlights across all windows.

    Feeds the aggregated candidate list (with their window indices) back to
    the model and asks for the final 3-6 highlights plus a short clip, in the
    single-shot output schema.
    """
    lines = "\n".join(
        f"[{int(c['start'])}-{int(c['end'])}] {c['title']}: {c['reason']}"
        for c in candidates
    )
    target = (
        f"\nThe editor wants highlights matching: {criteria.strip()}. "
        "Favour moments that fit; skip ones that do not.\n"
        if criteria.strip()
        else ""
    )
    dur = int(duration)
    return f"""You are a YouTube editor. A windowed pass over a high-quality \
gameplay recording "{name}" ({dur}s long) shortlisted these candidate moments \
(seconds). Some may duplicate each other across windows; keep at most one \
version of the same moment.
{target}
Pick the best moments and metadata. Reply with ONLY this JSON:
{{
  "video_title": "catchy YouTube title",
  "game": "game name if identifiable else null",
  "description": "2-3 sentence video description",
  "chapters": [{{"t": seconds, "label": "..."}}],
  "highlights": [{{"start": s1, "end": s2, "title": "snake_case_name", "reason": "why it works"}}],
  "short": {{"start": s1, "end": s2, "title": "snake_case_name"}},
  "thumbnail_prompt": "vivid art prompt for an image model, no text in image"
}}
Rules: 3-6 highlights, each 30-180s, pad a few seconds around the moment, no \
overlaps, start<end<={dur}. Short = funniest 20-45s moment. Valid JSON only — \
never put unescaped double quotes inside a string value.

CANDIDATES:
{lines}"""


SCORE_START, SCORE_END = 0.1, 0.9  # progress span the windowed pass owns


def _window_tick(report, done: int, total: int) -> None:
    """Cancel checkpoint plus a progress tick, once per window."""
    if report is None:
        return
    report.check()
    span = SCORE_END - SCORE_START
    report.progress("score", SCORE_START + span * done / max(total, 1))


def _validate_highlights(data: dict, candidates: list[dict], duration: float) -> dict:
    """Drop rank-pass highlights that have no support.

    The ranking prompt only ever saw the candidate shortlist, so a highlight
    that overlaps no candidate (or falls outside the video) was hallucinated
    — it has no transcript support and must not reach the bookmarks. Also
    enforces the 30-180s window the product's own prompt promises. Mutates
    and returns *data*.
    """
    if not candidates:
        return data  # caller refuses to rank with zero candidates (L1-4)
    kept = []
    for h in data.get("highlights", []):
        try:
            start = float(h.get("start"))
            end = float(h.get("end", start))
        except (TypeError, ValueError):
            continue
        if not (0 <= start < end <= duration):
            continue
        if end - start < 30.0 or end - start > 180.0:
            continue
        if not any(
            overlap_seconds(start, end, c["start"], c["end"]) > 0
            for c in candidates
        ):
            continue
        kept.append(h)
    data["highlights"] = kept
    return data


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the intersection of two [start, end) intervals."""
    if a_end <= b_start or b_end <= a_start:
        return 0.0
    return min(a_end, b_end) - max(a_start, b_start)


def _window_candidates(backend, prompt: str, attempts: int) -> tuple[list[dict], bool]:
    """Candidates for one window as ``(candidates, ok)``.

    ``ok`` is False when the model never returned a ``candidates`` list within
    *attempts* — that window contributed nothing because the model failed, not
    because the window was empty. The two look identical downstream, so the
    caller counts failures instead of ranking a shortlist built from a
    fraction of the video and reporting it as a clean run.
    """
    try:
        data = _chat_json(backend, prompt, attempts, valid=has_key_list("candidates"))
    except RuntimeError:
        return [], False
    return data["candidates"], True


def pick_highlights_windowed(
    cues: list[TranscriptCue],
    backend,
    duration: float,
    name: str,
    criteria: str = "",
    window_chars: int = WINDOW_CHARS,
    attempts: int = 3,
    report=None,
) -> dict:
    """Two-pass highlight picking for transcripts too long for one call.

    Pass 1 harvests candidate moments per window (each window sized to fit
    under *window_chars*), pass 2 ranks the shortlist into the final
    highlights with one more call. The ranking pass's prompt embeds only the
    candidate shortlist, so the full transcript never exceeds the model's
    context even for multi-hour recordings.

    *report* is an optional ``Reporter``; a window is the work unit, so it is
    checked for cancellation and gets a progress tick between calls. Without
    it a multi-hour run would sit silent and ignore cancel until every window
    had been scored.
    """
    windows = _window_chunks(cues, window_chars)
    candidates: list[dict] = []
    failed = 0
    total = len(windows)
    for i, window in enumerate(windows, start=1):
        _window_tick(report, i - 1, total)
        prompt = build_window_prompt(
            window, duration, name, criteria, window_idx=i, window_total=total
        )
        window_candidates, ok = _window_candidates(backend, prompt, attempts)
        failed += 0 if ok else 1
        candidates.extend(window_candidates)
    if report is not None:
        # ranking pass is a long call too: keep the loop cancellable and the
        # bar honest — it must not sit at 100% while still working
        report.check()
        report.progress("score", 0.95)
    if not candidates:
        raise RuntimeError(
            "windowed pass harvested zero candidates across all windows "
            f"({failed}/{total} windows failed the schema) — "
            "refusing to rank with no support (L1-4)"
        )
    rank = build_ranking_prompt(candidates, duration, name, criteria)
    final = _chat_json(backend, rank, attempts)
    final = _validate_highlights(final, candidates, duration)
    if not final.get("highlights"):
        raise RuntimeError("ranking pass produced no supported highlights")
    if report is not None:
        report.progress("score", 1.0)
    final["_chunked"] = True
    final["_candidates"] = candidates
    final["_windows"] = total
    final["_windows_failed"] = failed
    return final
