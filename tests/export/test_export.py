import json

from podmetrix.analyzer.bookmarks import Bookmark
from podmetrix.export import EXPORTERS

BMS = [
    Bookmark(time=0.0, title="Intro", score=0.9),
    Bookmark(time=65.0, title="Big play", score=0.8),
    Bookmark(time=130.5, title="Ending", score=0.7),
]


def test_all_formats_registered():
    assert set(EXPORTERS) == {"youtube", "csv", "edl", "premiere", "json", "fcpxml"}


def test_fcpxml_has_markers():
    out = EXPORTERS["fcpxml"](BMS)
    assert out.startswith("<?xml")
    assert "<fcpxml" in out
    assert out.count("<marker ") == len(BMS)
    assert "Big play" in out
    assert 'start="0/25s"' in out  # first bookmark at t=0
    # xml-escaped titles
    bad = [Bookmark(time=0.0, title="A & B <x>", score=0.5)]
    esc = EXPORTERS["fcpxml"](bad)
    assert "&amp;" in esc and "&lt;x&gt;" in esc


def test_youtube_chapters():
    out = EXPORTERS["youtube"](BMS)
    lines = out.strip().splitlines()
    assert lines[0].startswith("00:00")  # YouTube requires first chapter at 0:00
    assert "Intro" in lines[0]
    assert "01:05 Big play" in out
    assert "02:10 Ending" in out


def test_youtube_inserts_zero_when_first_after_start():
    bms = [Bookmark(time=30.0, title="Late", score=0.5)]
    out = EXPORTERS["youtube"](bms)
    assert out.strip().splitlines()[0].startswith("00:00")


def test_csv_has_header_and_rows():
    out = EXPORTERS["csv"](BMS)
    rows = out.strip().splitlines()
    assert rows[0].lower().startswith("time") or "," in rows[0]
    assert len(rows) == len(BMS) + 1  # header + 3


def test_edl_has_timecodes():
    out = EXPORTERS["edl"](BMS)
    assert "TITLE:" in out
    assert "00:00:00:00" in out  # first marker at 0


def test_premiere_csv_header():
    out = EXPORTERS["premiere"](BMS)
    assert out.splitlines()[0].startswith("Marker Name")


def test_premiere_marker_carries_its_context_and_span():
    """A marker with no description makes the editor open the footage to know why."""
    bms = [Bookmark(time=10.0, end=100.0, title="died", score=7,
                    reason="jellyfish plant fight")]
    row = EXPORTERS["premiere"](bms).splitlines()[1]
    assert "jellyfish plant fight" in row
    assert "00:00:10:00" in row and "00:01:40:00" in row  # in and out, not in twice
    assert "00:01:30:00" in row  # duration follows the span


def test_premiere_point_marker_has_no_duration():
    bms = [Bookmark(time=10.0, title="died", score=7)]
    row = EXPORTERS["premiere"](bms).splitlines()[1]
    assert row.endswith("00:00:10:00,00:00:10:00,00:00:00:00,Comment")


def test_generic_csv_carries_the_reason_column():
    bms = [Bookmark(time=10.0, title="died", score=7, reason="jellyfish plant fight")]
    out = EXPORTERS["csv"](bms)
    assert "reason" in out.splitlines()[0]
    assert "jellyfish plant fight" in out.splitlines()[1]


def test_json_roundtrips():
    out = EXPORTERS["json"](BMS)
    data = json.loads(out)
    assert len(data) == 3
    assert data[0]["title"] == "Intro"
    assert data[1]["time"] == 65.0


def test_frame_field_follows_the_declared_fps():
    """A 25fps timecode on 60fps footage puts every marker on the wrong frame."""
    bms = [Bookmark(time=10.5, title="x", score=1)]
    assert "00:00:10:12" in EXPORTERS["edl"](bms, 25)
    assert "00:00:10:30" in EXPORTERS["edl"](bms, 60)


def test_every_exporter_accepts_fps_so_callers_need_no_special_cases():
    bms = [Bookmark(time=1.0, title="x", score=1)]
    for name, writer in EXPORTERS.items():
        assert writer(bms, 60), name


def test_youtube_no_duplicate_zero_for_subsecond_first_bookmark():
    bms = [Bookmark(time=0.4, title="Cold open", score=0.5),
           Bookmark(time=65.0, title="Big play", score=0.8)]
    lines = EXPORTERS["youtube"](bms).splitlines()
    assert [ln for ln in lines if ln.startswith("00:00")] == ["00:00 Cold open"]
    assert "Intro" not in "\n".join(lines)


def test_fcpxml_with_quotes_ampersand_and_angle_brackets_parses():
    from xml.etree import ElementTree

    bad = [Bookmark(time=1.0, title='He said "clip that" & <left>', score=0.5)]
    root = ElementTree.fromstring(EXPORTERS["fcpxml"](bad))
    marker = root.find(".//marker")
    assert marker is not None
    assert marker.get("value") == 'He said "clip that" & <left>'
