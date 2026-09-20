from podmetrix.analyzer.scenes import detect_scenes
from podmetrix.analyzer.segments import Segment

FIXTURE = "tests/fixtures/sample.mp4"
DUR = 10.0


def test_detect_scenes_contiguous():
    segs = detect_scenes(FIXTURE)
    assert len(segs) >= 2, "hard cut at 5s should yield >=2 scenes"
    assert all(isinstance(s, Segment) for s in segs)
    # ordered, starts at 0
    assert abs(segs[0].start - 0.0) < 0.05
    # contiguous, no gaps/overlaps
    for prev, cur in zip(segs, segs[1:]):
        assert abs(cur.start - prev.end) < 0.1, "gap/overlap between segments"
        assert cur.start >= prev.start
    # covers full duration
    assert abs(segs[-1].end - DUR) < 0.4
