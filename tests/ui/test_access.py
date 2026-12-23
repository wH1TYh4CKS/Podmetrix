"""The server must not hand files to the network."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from podmetrix.ui.server import app

client = TestClient(app)
SAMPLE = Path("tests/fixtures/sample.mp4")
MOCK = {"kind": "mock", "scores": [0.9, 0.9]}


def _analyze(path, **extra):
    return client.post("/analyze", json={"video_path": str(path), "backend": MOCK,
                                         "mode": "vision", **extra})


@pytest.fixture
def media_dir(tmp_path, monkeypatch):
    folder = tmp_path / "media"
    folder.mkdir()
    shutil.copy(SAMPLE, folder / "clip.mp4")
    monkeypatch.setenv("PODMETRIX_MEDIA_DIR", str(folder))
    return folder


def test_a_text_file_is_refused_and_creates_no_job(tmp_path):
    secret = tmp_path / "notes.txt"
    secret.write_text("not a video, and private")
    r = _analyze(secret)
    assert r.status_code == 400
    assert "job_id" not in r.json()


def test_a_text_file_inside_the_media_folder_is_still_refused(media_dir):
    (media_dir / "notes.txt").write_text("private")
    assert _analyze(media_dir / "notes.txt").status_code == 400


def test_a_video_outside_the_media_folder_is_refused(media_dir, tmp_path):
    outside = tmp_path / "outside.mp4"
    shutil.copy(SAMPLE, outside)
    r = _analyze(outside)
    assert r.status_code == 400
    assert "media folder" in r.json()["detail"]


def test_dot_dot_and_symlink_escapes_are_refused(media_dir, tmp_path):
    outside = tmp_path / "outside.mp4"
    shutil.copy(SAMPLE, outside)
    (media_dir / "link.mp4").symlink_to(outside)
    assert _analyze(media_dir / "link.mp4").status_code == 400
    assert _analyze(media_dir / ".." / "outside.mp4").status_code == 400


def test_a_video_inside_the_media_folder_is_accepted_and_served(media_dir):
    r = _analyze(media_dir / "clip.mp4")
    assert r.status_code == 200
    assert client.get(f"/media/{r.json()['job_id']}").status_code == 200


def test_probe_applies_the_same_folder_rule(media_dir, tmp_path):
    outside = tmp_path / "outside.mp4"
    shutil.copy(SAMPLE, outside)
    r = client.post("/probe", json={"video_path": str(outside)})
    assert r.status_code == 400


def test_a_foreign_host_header_is_refused():
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/config", headers={"host": "evil.example:8765"}).status_code == 400


def test_localhost_names_are_accepted():
    for host in ("localhost:8765", "127.0.0.1:8765", "[::1]:8765"):
        assert client.get("/config", headers={"host": host}).status_code == 200


def test_compose_publishes_the_port_on_loopback_only():
    text = Path("docker-compose.yml").read_text()
    assert '"127.0.0.1:8765:8765"' in text
    assert '- "8765:8765"' not in text
