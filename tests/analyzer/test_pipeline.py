from podmetrix.analyzer.bookmarks import Bookmark
from podmetrix.analyzer.pipeline import analyze, merge_bookmarks
from podmetrix.analyzer.segments import Segment
from podmetrix.backends.mock import MockBackend


def test_merge_adjacent_kept():
    # two contiguous kept segments merge into one bookmark
    bms = [
        (Segment(start=0.0, end=5.0), 0.9, "a"),
        (Segment(start=5.0, end=10.0), 0.8, "b"),
        (Segment(start=50.0, end=55.0), 0.7, "c"),
    ]
    out = merge_bookmarks(bms)
    assert len(out) == 2
    assert out[0].time == 0.0
    assert out[1].time == 50.0


def test_merge_within_gap_collapses_fragmented_moment():
    # scenes a real fast-cut sequence fragments into, several seconds apart —
    # this is the case the 0.05s tolerance used to miss entirely
    bms = [
        (Segment(start=0.0, end=2.0), 0.9, "a"),
        (Segment(start=6.0, end=8.0), 0.8, "b"),
        (Segment(start=15.0, end=17.0), 1.0, "c"),
    ]
    out = merge_bookmarks(bms)
    assert len(out) == 1
    assert out[0].time == 0.0
    assert out[0].score == 1.0


def test_merge_beyond_gap_stays_separate():
    bms = [
        (Segment(start=0.0, end=5.0), 0.9, "a"),
        (Segment(start=30.0, end=35.0), 0.8, "b"),
    ]
    out = merge_bookmarks(bms, gap=15.0)
    assert len(out) == 2


def test_analyze_thresholds_and_merges(monkeypatch):
    scenes = [
        Segment(start=0.0, end=5.0),
        Segment(start=5.0, end=10.0),
        Segment(start=10.0, end=15.0),
    ]
    monkeypatch.setattr("podmetrix.analyzer.pipeline.detect_scenes", lambda p: scenes)
    monkeypatch.setattr("podmetrix.analyzer.pipeline.transcribe", lambda p, **kw: [])
    monkeypatch.setattr("podmetrix.analyzer.pipeline.sample_frames", lambda p, s, n=3: [b"\xff\xd8x"])
    # scores 0.9, 0.2, 0.8 with threshold 0.5 -> scene0 and scene2 kept; the
    # 5s gap between them (scene1 fell below threshold) is within the merge
    # window, so they collapse into one bookmark for the whole run
    backend = MockBackend([0.9, 0.2, 0.8])
    out = analyze("video.mp4", backend, threshold=0.5)
    assert [round(b.time) for b in out] == [0]
    assert out[0].score == 0.9
    assert all(isinstance(b, Bookmark) for b in out)
