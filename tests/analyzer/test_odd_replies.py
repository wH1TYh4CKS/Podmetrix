"""Odd model replies must not lose the rest of a run."""

import json
import math

import pytest

from podmetrix.analyzer.highlights import parse_highlights, parse_seconds
from podmetrix.analyzer.pipeline import _bookmarks_from_highlights, analyze
from podmetrix.analyzer.progress import Reporter
from podmetrix.backends.base import BackendError

VIDEO = "tests/fixtures/sample.mp4"


@pytest.mark.parametrize("raw,expected", [
    (90, 90.0), ("90", 90.0), ("12:30", 750.0), ("1:02:03", 3723.0), (" 0:05 ", 5.0),
    (None, None), ("soon", None), ("", None), (True, None),
])
def test_parse_seconds(raw, expected):
    assert parse_seconds(raw) == expected


def test_quoted_timestamps_become_seconds():
    data = parse_highlights('{"highlights": [{"start": "12:30", "end": "14:00", "title": "t", "reason": "r"}]}')
    assert data["highlights"][0]["start"] == 750.0
    assert data["highlights"][0]["end"] == 840.0


def test_missing_title_and_reason_are_filled_in():
    data = parse_highlights('{"highlights": [{"start": 10, "end": 50}]}')
    bms = _bookmarks_from_highlights(data, duration=100.0)
    assert len(bms) == 1 and bms[0].title and bms[0].reason == ""


def test_impossible_items_are_dropped_and_the_rest_kept():
    data = parse_highlights(json.dumps({"highlights": [
        {"start": 99999, "end": 100100, "title": "beyond the video"},
        {"start": "soon", "end": 5, "title": "no time"},
        {"title": "no start"},
        {"start": 10, "end": 50, "title": "good"},
    ]}))
    bms = _bookmarks_from_highlights(data, duration=100.0)
    assert [b.title for b in bms] == ["good"]


def test_empty_object_reply_gives_no_bookmarks_and_no_crash():
    assert _bookmarks_from_highlights(parse_highlights("{}"), duration=100.0) == []


class RefusesFirstScene:
    """Refuses every attempt on the first scene, scores the second."""

    def __init__(self):
        self.calls = 0

    def score(self, frames, transcript, criteria=""):
        self.calls += 1
        if self.calls <= 2:  # first scene: initial try and one retry
            raise BackendError("no interest score in reply: 'I cannot help'")
        return 0.9


def test_a_refused_scene_is_retried_then_recorded_as_unscored_and_the_run_continues():
    report = Reporter()
    bms = analyze(VIDEO, RefusesFirstScene(), threshold=0.5, report=report, cues=[])
    assert [b.time for b in bms] == [5.0]
    assert report.unscored == [0.0]


@pytest.mark.parametrize("bad", ["NaN", '"nan"', "Infinity", '"inf"', "1e999"])
@pytest.mark.parametrize("duration", [None, 100.0])
@pytest.mark.parametrize("field", ["start", "end"])
def test_a_non_finite_time_never_becomes_a_marker(bad, duration, field):
    item = {"start": "10", "end": "50"}
    item[field] = "@@"
    text = json.dumps({"highlights": [item, {"start": 20, "end": 60, "title": "ok"}]})
    text = text.replace('"@@"', bad)
    bms = _bookmarks_from_highlights(parse_highlights(text), duration)
    assert all(math.isfinite(b.time) for b in bms)
    assert all(b.end is None or math.isfinite(b.end) for b in bms)
    if field == "start":
        assert [b.time for b in bms] == [20.0]


@pytest.mark.parametrize("quote", ['"', ""])
def test_colon_times_are_read_the_same_with_and_without_quotes(quote):
    def one(t):
        text = '{"highlights": [{"start": %s%s%s, "title": "t"}]}' % (quote, t, quote)
        items = parse_highlights(text)["highlights"]
        return items[0]["start"] if items else None

    assert one("12:30") == 750.0
    assert one("1:02:03") == 3723.0
    assert one("1:2:3:4") is None


@pytest.mark.parametrize("fmt", ["youtube", "csv", "edl", "premiere", "json", "fcpxml"])
@pytest.mark.parametrize("huge", ["1e308", '"1e308"', "400000", '"111:00:00"'])
def test_an_absurd_start_is_dropped_and_no_export_fails(huge, fmt):
    from podmetrix.export import EXPORTERS

    text = '{"highlights": [{"start": %s, "title": "x"}, {"start": 5, "title": "ok"}]}' % huge
    bms = _bookmarks_from_highlights(parse_highlights(text), None)
    assert [b.time for b in bms] == [5.0]
    assert EXPORTERS[fmt](bms)


def test_a_time_up_to_one_hundred_hours_is_kept():
    assert parse_seconds(360000) == 360000.0
    assert parse_seconds(360001) is None
    assert parse_seconds("100:00:00") == 360000.0
