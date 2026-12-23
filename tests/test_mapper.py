"""Index rows -> timeline markers. Mapper rules: nothing dropped, nothing invented."""

import json

import pytest

from podmetrix.mapper import (
    UNREADABLE,
    bookmarks_from_index,
    event_bookmarks,
    load_index,
    stretch_bookmark,
)

ROW = {
    "index": 19,
    "start": 1710.0,
    "end": 1800.0,
    "label": "Streamer dies to jellyfish plant",
    "score": 7,
    "events": [
        {"at": 1712.0, "text": "gets electrocuted by a jellyfish plant"},
        {"at": 1776.0, "text": "takes significant damage and dies"},
    ],
}

DULL = {"start": 1800.0, "end": 1890.0, "label": "walking, nothing happens",
        "score": 1, "events": []}

BROKEN = {"start": 1890.0, "end": 1980.0, "label": None, "score": None,
          "events": [], "error": "unparseable: 'sure! here is'"}


def test_each_event_becomes_a_marker_at_its_own_second():
    marks = event_bookmarks(ROW)
    assert [m.time for m in marks] == [1712.0, 1776.0]
    assert marks[0].title == "gets electrocuted by a jellyfish plant"


def test_event_marker_carries_its_stretch_label_as_context():
    assert event_bookmarks(ROW)[0].reason == "Streamer dies to jellyfish plant"


def test_stretch_marker_spans_the_tile_and_lists_its_events():
    bm = stretch_bookmark(ROW)
    assert (bm.time, bm.end) == (1710.0, 1800.0)
    assert bm.reason == ("gets electrocuted by a jellyfish plant • "
                         "takes significant damage and dies")


def test_a_dull_stretch_still_reaches_the_timeline():
    """Silence in the map is indistinguishable from a failure to look."""
    marks = bookmarks_from_index([DULL])
    assert [m.title for m in marks] == ["walking, nothing happens"]


def test_a_stretch_the_model_could_not_answer_is_marked_as_a_hole():
    marks = bookmarks_from_index([BROKEN])
    assert [m.title for m in marks] == [UNREADABLE]


def test_nothing_is_filtered_by_rank():
    """v1 maps; judging what is worth keeping is v2."""
    marks = bookmarks_from_index([ROW, DULL, BROKEN])
    assert len(marks) == 4
    assert min(m.score for m in marks) == 0.0


def test_markers_come_out_chronological_whatever_the_file_order():
    marks = bookmarks_from_index([DULL, ROW])
    assert [m.time for m in marks] == sorted(m.time for m in marks)


def test_an_event_without_a_time_falls_back_to_its_stretch_start():
    row = {**ROW, "events": [{"at": None, "text": "something happened"}]}
    assert event_bookmarks(row)[0].time == 1710.0


def test_empty_event_text_is_not_a_marker():
    row = {**ROW, "events": [{"at": 1712.0, "text": "   "}]}
    assert event_bookmarks(row) == []


def test_long_event_text_is_trimmed_to_read_on_a_timeline():
    row = {**ROW, "events": [{"at": 1712.0, "text": "x" * 500}]}
    assert len(event_bookmarks(row)[0].title) == 80


def test_unknown_level_is_refused():
    with pytest.raises(ValueError):
        bookmarks_from_index([ROW], level="chapters")


def test_index_is_read_in_timeline_order(tmp_path):
    path = tmp_path / "index.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (DULL, ROW)) + "\n")
    assert [r["start"] for r in load_index(path)] == [1710.0, 1800.0]


def test_offset_moves_markers_for_a_timeline_that_starts_at_an_hour():
    """Resolve starts timelines at 01:00:00:00; a zero-based marker lands nowhere."""
    marks = bookmarks_from_index([ROW], offset=3600.0)
    assert [m.time for m in marks] == [5312.0, 5376.0]


def test_offset_moves_a_span_end_with_its_start():
    marks = bookmarks_from_index([DULL], level="stretch", offset=3600.0)
    assert (marks[0].time, marks[0].end) == (5400.0, 5490.0)


def test_no_offset_leaves_markers_alone():
    assert bookmarks_from_index([ROW])[0].time == 1712.0


def test_index_score_is_rescaled_to_the_zero_to_one_scale_of_the_page():
    # The index scores 0-10; the page shows score * 100 as a percentage, so an
    # unscaled 8 would be displayed as 800%.
    assert [m.score for m in event_bookmarks(ROW)] == [0.7, 0.7]
    assert stretch_bookmark({**ROW, "score": 25}).score == 1.0
