from podmetrix.analyzer.transcript import TranscriptCue, window_for
from podmetrix.analyzer.segments import Segment


def test_window_for_joins_overlapping_cues():
    cues = [
        TranscriptCue(start=0.0, end=2.0, text="hello"),
        TranscriptCue(start=2.0, end=4.0, text="world"),
        TranscriptCue(start=8.0, end=9.0, text="later"),
    ]
    seg = Segment(start=1.0, end=5.0)
    out = window_for(cues, seg)
    assert "hello" in out and "world" in out
    assert "later" not in out


def test_window_for_empty_when_no_overlap():
    cues = [TranscriptCue(start=0.0, end=1.0, text="x")]
    seg = Segment(start=5.0, end=6.0)
    assert window_for(cues, seg) == ""
