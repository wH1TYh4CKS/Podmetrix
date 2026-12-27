import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from podmetrix.backends.base import BackendError
from podmetrix.ui.server import JOBS, app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_whisper(monkeypatch):
    # HTTP-layer test: skip real transcription (whisper model download)
    monkeypatch.setattr("podmetrix.analyzer.pipeline.transcribe", lambda p, **kw: [])


def _run_job():
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "mock", "scores": [0.9, 0.9, 0.9, 0.9]},
        "threshold": 0.5,
        "mode": "vision",
    })
    assert r.status_code == 200
    jid = r.json()["job_id"]
    # poll until done (bounded)
    s: dict = {}
    for _ in range(100):
        s = client.get(f"/jobs/{jid}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert s["status"] == "done", s
    return jid


def test_analyze_then_bookmarks_and_export():
    jid = _run_job()
    bms = client.get(f"/bookmarks/{jid}").json()
    assert len(bms) >= 1
    yt = client.post(f"/export/{jid}", params={"fmt": "youtube"})
    assert yt.status_code == 200
    assert yt.text.splitlines()[0].startswith("00:00")


def test_bad_backend_config_400():
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "nope"},
    })
    assert r.status_code == 400


def test_edit_bookmarks_roundtrip():
    jid = _run_job()
    client.post(f"/bookmarks/{jid}", json=[
        {"time": 1.0, "title": "Edited", "score": 1.0},
    ])
    bms = client.get(f"/bookmarks/{jid}").json()
    assert len(bms) == 1
    assert bms[0]["time"] == 1.0
    assert bms[0]["title"] == "Edited"
    assert bms[0]["score"] == 1.0


def test_transcript_mode_report(monkeypatch):
    from podmetrix.analyzer.transcript import TranscriptCue

    monkeypatch.setattr(
        "podmetrix.analyzer.pipeline.transcribe",
        lambda p, **kw: [TranscriptCue(start=0.0, end=5.0, text="hi")],
    )
    reply = (
        '{"video_title": "T", "description": "d", "chapters": [{"t": 0, "label": "a"}],'
        ' "highlights": [{"start": 1, "end": 4, "title": "x", "reason": "r"}],'
        ' "short": null, "thumbnail_prompt": ""}'
    )
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "mock", "replies": [reply]},
        "mode": "transcript",
    })
    assert r.status_code == 200
    jid = r.json()["job_id"]
    s: dict = {}
    for _ in range(100):
        s = client.get(f"/jobs/{jid}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert s["status"] == "done", s
    bms = client.get(f"/bookmarks/{jid}").json()
    assert bms[0]["time"] == 1.0 and bms[0]["reason"] == "r"
    rep = client.get(f"/report/{jid}").json()
    assert rep["video_title"] == "T"
    assert "transcript" in rep["timing"]


def test_unknown_mode_400():
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "mock", "scores": []},
        "mode": "psychic",
    })
    assert r.status_code == 400


def test_progress_stream_emits_named_events():
    jid = _run_job()
    events = []
    with client.stream("GET", f"/progress/{jid}") as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                events.append(line[len("event: "):])
                if events[-1] in ("done", "cancelled", "error_event"):
                    break
    assert events[-1] == "done"
    assert "progress" in events
    assert "moment" in events  # highlights stream while the job is still running


def test_progress_stream_on_finished_job_with_empty_queue_ends():
    jid = _run_job()
    with client.stream("GET", f"/progress/{jid}") as r:  # first client drains the queue
        for line in r.iter_lines():
            if line == "event: done":
                break
    events = []
    with client.stream("GET", f"/progress/{jid}") as r:  # reconnect: queue is empty
        for line in r.iter_lines():
            if line.startswith("event: "):
                events.append(line[len("event: "):])
    assert events == ["done"]


def test_cancel_stops_job_and_keeps_partial_moments(monkeypatch):
    from podmetrix.analyzer.segments import Segment

    scenes = [Segment(start=float(i), end=float(i) + 1.0) for i in range(30)]
    monkeypatch.setattr("podmetrix.analyzer.pipeline.detect_scenes", lambda p: scenes)
    monkeypatch.setattr(
        "podmetrix.analyzer.pipeline.sample_frames",
        lambda p, s, n=3: (time.sleep(0.05), [b"\xff\xd8x"])[1],
    )
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "mock", "scores": [0.9] * 30},
        "threshold": 0.5,
        "mode": "vision",
    })
    jid = r.json()["job_id"]

    for _ in range(100):  # wait for the first streamed moment
        if client.get(f"/bookmarks/{jid}").json():
            break
        time.sleep(0.05)

    assert client.post(f"/cancel/{jid}").json()["status"] == "cancelling"
    s: dict = {}
    for _ in range(100):
        s = client.get(f"/jobs/{jid}").json()
        if s["status"] != "running":
            break
        time.sleep(0.05)
    assert s["status"] == "cancelled", s
    kept = client.get(f"/bookmarks/{jid}").json()
    assert len(kept) >= 1  # cancelling keeps what was already found
    assert len(kept) < 30  # ...and it really stopped early


def test_probe_rejects_missing_file():
    r = client.post("/probe", json={"video_path": "/no/such/file.mp4"})
    assert r.status_code == 400


def test_missing_video_400():
    r = client.post("/analyze", json={
        "video_path": "/no/such/file.mp4",
        "backend": {"kind": "mock", "scores": []},
    })
    assert r.status_code == 400
    assert "not found" in r.json()["detail"]


def test_analyze_without_a_backend_says_what_is_missing():
    r = client.post("/analyze", json={"video_path": "tests/fixtures/sample.mp4"})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail != "'backend'" and "backend" in detail and "missing" in detail


def test_an_audio_only_file_is_refused_and_creates_no_job(tmp_path):
    audio = tmp_path / "tone.mp4"
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", str(audio)],
        capture_output=True, check=False,
    )
    assert made.returncode == 0, made.stderr
    r = client.post("/analyze", json={
        "video_path": str(audio), "backend": {"kind": "mock"}, "mode": "vision"})
    assert r.status_code == 400
    assert "no video stream" in r.json()["detail"]
    assert "job_id" not in r.json()


class _RefusesFirstScene:
    """Refuses both tries on the first scene, scores the others."""

    def __init__(self):
        self.calls = 0

    def score(self, frames, transcript, criteria=""):
        self.calls += 1
        if self.calls <= 2:
            raise BackendError("no interest score in reply: 'I cannot help'")
        return 0.9


def test_scenes_the_model_never_scored_reach_the_job_report(monkeypatch):
    monkeypatch.setattr("podmetrix.ui.server.build_backend", lambda cfg: _RefusesFirstScene())
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4", "backend": {"kind": "mock"},
        "threshold": 0.5, "mode": "vision"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(100):
        if client.get(f"/jobs/{jid}").json()["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert JOBS[jid].status == "done"
    assert JOBS[jid].report["unscored_scenes"] == [0.0]


@pytest.mark.parametrize("threshold", ["abc", None, [], "nan", "inf"])
def test_analyze_rejects_bad_threshold(threshold):
    r = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4",
        "backend": {"kind": "mock", "scores": [0.9]},
        "threshold": threshold,
        "mode": "vision",
    })
    assert r.status_code == 400
    assert "threshold" in r.json()["detail"]


@pytest.mark.parametrize("row", [
    {"time": "abc", "title": "x", "score": 0.5},
    {"title": "no time", "score": 0.5},
    {"time": 1.0, "title": "x", "score": "nan"},
    {"time": "inf", "title": "x", "score": 0.5},
    {"time": 1.0, "title": "x", "score": 0.5, "end": "nan"},
])
def test_set_bookmarks_rejects_bad_row(row):
    jid = _run_job()
    before = client.get(f"/bookmarks/{jid}").json()
    r = client.post(f"/bookmarks/{jid}", json=[row])
    assert r.status_code == 400
    assert client.get(f"/bookmarks/{jid}").json() == before
