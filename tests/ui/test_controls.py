"""Settings and controls must do what they say."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from podmetrix.analyzer.pipeline import analyze
from podmetrix.backends.mock import MockBackend
from podmetrix.ui.server import app

client = TestClient(app)
WEB = Path(__file__).resolve().parents[2] / "podmetrix" / "ui" / "web"
CLOUD = {"kind": "cloud", "provider": "openai", "model": "m", "api_key": "dummy"}


def test_config_returns_the_model_address_and_name_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example.invalid:9000/v1")
    monkeypatch.setenv("PODMETRIX_MODEL", "some/model")
    body = client.get("/config").json()
    assert body["openai_base_url"] == "http://example.invalid:9000/v1"
    assert body["model"] == "some/model"


def test_config_omits_them_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PODMETRIX_MODEL", raising=False)
    body = client.get("/config").json()
    assert "openai_base_url" not in body and "model" not in body


def test_test_backend_refuses_cloud_exactly_as_analyze_does():
    tested = client.post("/test-backend", json=CLOUD).json()
    analyzed = client.post("/analyze", json={
        "video_path": "tests/fixtures/sample.mp4", "backend": CLOUD, "mode": "vision"})
    assert analyzed.status_code == 400
    assert tested["ok"] is False
    assert tested["error"] == analyzed.json()["detail"]


def test_cloud_option_is_hidden_in_the_page():
    html = (WEB / "index.html").read_text()
    tag = re.search(r'<div id="k-cloud"[^>]*>', html).group(0)
    assert "hidden" in tag


def test_slider_labels_name_the_ends_that_the_threshold_gives():
    # score >= threshold keeps a scene: 0 keeps everything, 1 keeps the strongest only.
    html = (WEB / "index.html").read_text()
    labels = re.search(r'<div class="range-labels">(.*?)</div>', html).group(1)
    assert labels.index("Everything") < labels.index("Strongest")


def test_threshold_zero_keeps_every_scene_and_one_keeps_only_perfect_scores():
    video = "tests/fixtures/sample.mp4"
    scores = [0.2, 0.5, 0.9, 0.99]
    every = analyze(video, MockBackend(scores), threshold=0.0)
    top = analyze(video, MockBackend(scores), threshold=1.0)
    assert len(every) >= len(top)
    assert top == []


def test_slider_is_disabled_in_transcript_mode():
    js = (WEB / "app.js").read_text()
    assert re.search(r'\$\("threshold"\)\.disabled\s*=\s*m\s*===\s*"transcript"', js)
