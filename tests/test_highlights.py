import json

import pytest

from podmetrix.analyzer.highlights import (
    build_highlight_prompt,
    parse_highlights,
    pick_highlights,
)
from podmetrix.analyzer.transcript import TranscriptCue
from podmetrix.backends.mock import MockBackend


def test_parse_trailing_commas():
    text = '{"a": 1, "b": [2, 3,],}'
    result = parse_highlights(text)
    assert result == {"a": 1, "b": [2, 3]}


def test_parse_mmss():
    text = '{"start": 1:30, "end": 2:05}'
    result = parse_highlights(text)
    assert result["start"] == 90
    assert result["end"] == 125


def test_parse_no_json_raises():
    with pytest.raises(ValueError):
        parse_highlights("no json here")


def test_prompt_includes_criteria():
    prompt_with = build_highlight_prompt([], 10.0, "test", criteria="clutch plays")
    prompt_without = build_highlight_prompt([], 10.0, "test")
    assert "clutch plays" in prompt_with
    assert "The editor wants" not in prompt_without


def test_pick_retries_then_raises():
    backend = MockBackend(replies=["junk", "junk", "junk"])
    with pytest.raises(RuntimeError):
        pick_highlights([], backend, 10.0, "test")


def test_analyze_transcript(monkeypatch):
    from podmetrix.analyzer.pipeline import analyze_transcript

    cues = [
        TranscriptCue(start=0.0, end=5.0, text="hello"),
        TranscriptCue(start=5.0, end=10.0, text="big play"),
    ]
    monkeypatch.setattr("podmetrix.analyzer.pipeline.transcribe", lambda *a, **k: cues)

    data = {
        "video_title": "Cool Video",
        "game": "GameName",
        "description": "A great video.",
        "chapters": [{"t": 0, "label": "start"}],
        "highlights": [{"start": 2, "end": 8, "title": "big_play", "reason": "hype"}],
        "short": {"start": 3, "end": 5, "title": "funny"},
        "thumbnail_prompt": "a cool scene",
    }
    backend = MockBackend(replies=[json.dumps(data)])

    from podmetrix.analyzer.progress import Reporter

    phases, phases_done, streamed = [], [], []
    reporter = Reporter(
        on_progress=lambda phase, frac: phases.append(phase),
        on_phase_done=phases_done.append,
        on_moment=streamed.append,
    )

    bookmarks, report = analyze_transcript("fake.mp4", backend, report=reporter)

    assert len(bookmarks) == 1
    b = bookmarks[0]
    assert b.time == 2.0
    assert b.end == 8.0
    assert b.reason == "hype"
    assert b.kind == "ai"
    assert b.score == 1.0

    assert report["video_title"] == "Cool Video"
    assert report["chapters"] == [{"t": 0, "label": "start"}]
    assert "timing" in report
    assert "transcript" in report["timing"]

    # phases are reported in order, and the highlight streams before the job ends
    assert phases == ["transcribe", "score"]
    assert phases_done == ["transcribe", "score"]
    assert [b.time for b in streamed] == [2.0]


def test_analyze_transcript_empty_cues_raises(monkeypatch):
    from podmetrix.analyzer.pipeline import analyze_transcript

    monkeypatch.setattr("podmetrix.analyzer.pipeline.transcribe", lambda *a, **k: [])
    with pytest.raises(RuntimeError, match="no text"):
        analyze_transcript("fake.mp4", MockBackend(replies=["{}"]))
