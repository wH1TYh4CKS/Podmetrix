import subprocess

import pytest

from podmetrix.analyzer import reel
from podmetrix.analyzer.bookmarks import Bookmark


def test_extract_clip_raises_reelerror_when_ffmpeg_missing(monkeypatch, tmp_path):
    def fake_run(*a, **k):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(reel.ReelError, match="ffmpeg not installed"):
        reel.extract_clip("video.mp4", 0.0, tmp_path / "seg.mp4")


def test_extract_clip_raises_reelerror_on_ffmpeg_failure(monkeypatch, tmp_path):
    def fake_run(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"boom")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(reel.ReelError, match="ffmpeg failed"):
        reel.extract_clip("video.mp4", 0.0, tmp_path / "seg.mp4")


def test_concat_clips_raises_reelerror_on_failure(monkeypatch, tmp_path):
    def fake_run(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"concat boom")

    monkeypatch.setattr(subprocess, "run", fake_run)
    seg = tmp_path / "seg000.mp4"
    seg.write_bytes(b"")
    with pytest.raises(reel.ReelError, match="reel concat failed"):
        reel.concat_clips([seg], tmp_path / "reel.mp4")


def test_build_reel_raises_valueerror_when_nothing_to_assemble():
    with pytest.raises(ValueError, match="no highlights"):
        reel.build_reel("video.mp4", [])


def test_build_reel_happy_path(monkeypatch, tmp_path):
    calls = []

    def fake_extract_clip(video_path, start, dest, clip_seconds=reel.CLIP_SECONDS):
        calls.append(("extract", start, dest))
        dest.write_bytes(b"")

    def fake_concat_clips(segments, dest):
        calls.append(("concat", len(segments), dest))
        dest.write_bytes(b"")

    monkeypatch.setattr(reel, "extract_clip", fake_extract_clip)
    monkeypatch.setattr(reel, "concat_clips", fake_concat_clips)
    monkeypatch.setattr(reel.tempfile, "mkdtemp", lambda prefix="": str(tmp_path))

    bms = [Bookmark(time=10.0, title="a", score=0.9), Bookmark(time=30.0, title="b", score=0.8)]
    out, count = reel.build_reel("video.mp4", bms, seconds=12.0)

    assert count == 2
    assert out == tmp_path / "reel.mp4"
    assert calls[0][0] == "extract" and calls[1][0] == "extract"
    assert calls[2] == ("concat", 2, tmp_path / "reel.mp4")
