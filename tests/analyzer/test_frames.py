from podmetrix.analyzer.frames import sample_frames
from podmetrix.analyzer.segments import Segment

FIXTURE = "tests/fixtures/sample.mp4"


def test_sample_frames_returns_n_jpegs():
    seg = Segment(start=0.0, end=5.0)
    frames = sample_frames(FIXTURE, seg, n=3)
    assert len(frames) == 3
    for f in frames:
        assert isinstance(f, (bytes, bytearray))
        assert f[:2] == b"\xff\xd8", "not a JPEG"  # SOI marker
        assert len(f) > 100
