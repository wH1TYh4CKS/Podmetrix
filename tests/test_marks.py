"""Marks file parsing — the ground truth for lie/miss scoring."""
import pytest

from benchmark.marks import (
    Mark,
    MarkFormatError,
    Slice,
    load_marks,
    parse_line,
    parse_timecode,
)


@pytest.mark.parametrize(
    "text,seconds",
    [("1334", 1334.0), ("22:14", 1334.0), ("1:45:30", 6330.0), ("0:00", 0.0)],
)
def test_timecode_forms(text, seconds):
    assert parse_timecode(text) == seconds


@pytest.mark.parametrize("bad", ["1:2:3:4", "abc", "-5", "22:75", "1:99:00"])
def test_bad_timecode_raises(bad):
    """A mistyped time that silently parses puts a mark in the wrong place."""
    with pytest.raises(MarkFormatError):
        parse_timecode(bad)


def test_slice_header():
    assert parse_line("# slice 20:00-30:00") == Slice(1200.0, 1800.0)


def test_comment_and_blank_ignored():
    assert parse_line("# just a note to self") is None
    assert parse_line("   ") is None


def test_range_mark():
    assert parse_line("22:14-22:20 caught a fish") == Mark(1334.0, 1340.0, "caught a fish")


def test_instant_mark_gets_default_span():
    """A bare instant is a real mark; demanding an end invites fake precision."""
    assert parse_line("22:14 caught a fish", default_span=10.0) == Mark(
        1334.0, 1344.0, "caught a fish"
    )


def test_backwards_marks_rejected():
    with pytest.raises(MarkFormatError):
        parse_line("22:20-22:14 nope")
    with pytest.raises(MarkFormatError):
        parse_line("# slice 30:00-20:00")


def test_mark_without_note_rejected():
    with pytest.raises(MarkFormatError):
        parse_line("22:14")


def test_load_orders_marks_and_reports_orphans(tmp_path):
    path = tmp_path / "marks.txt"
    path.write_text(
        "# slice 20:00-30:00\n"
        "25:03-25:22 died to a stalker\n"
        "22:14 caught a fish\n"
        "\n"
        "# slice 1:45:00-1:55:00\n"
        "1:46:02 masayoshi jokes about the tank\n"
        "3:10:00 marked outside any slice\n"
    )
    marked = load_marks(path)

    assert len(marked.slices) == 2
    assert marked.marked_seconds == 1200.0
    assert [m.note for m in marked.marks][:2] == ["caught a fish", "died to a stalker"]
    assert [m.note for m in marked.orphans()] == ["marked outside any slice"]


def test_load_reports_line_number(tmp_path):
    path = tmp_path / "marks.txt"
    path.write_text("# slice 0:00-1:00\n0:10 fine\n99:99 broken\n")
    with pytest.raises(MarkFormatError, match="line 3"):
        load_marks(path)


def test_mark_straddling_slice_edge_is_not_an_orphan(tmp_path):
    """Events don't respect the boundary you picked; overlap is enough."""
    path = tmp_path / "marks.txt"
    path.write_text("# slice 20:00-30:00\n29:55-30:20 died right on the edge\n")
    assert load_marks(path).orphans() == ()
