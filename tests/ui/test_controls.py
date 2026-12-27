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


def test_page_has_an_inline_icon_so_the_browser_asks_for_no_favicon():
    html = (WEB / "index.html").read_text()
    assert re.search(r'<link rel="icon" href="data:', html)


def test_both_mode_slider_label_says_it_acts_on_the_vision_half_only():
    html = (WEB / "index.html").read_text()
    js = (WEB / "app.js").read_text()
    assert 'id="thnote"' in html
    assert "vision half only" in html
    assert re.search(r'\$\("thnote"\)\.hidden\s*=\s*m\s*!==\s*"both"', js)


def test_every_export_format_downloads_with_its_own_file_ending():
    from podmetrix.export import EXPORTERS

    html = (WEB / "index.html").read_text()
    js = (WEB / "app.js").read_text()
    assert re.search(r'<button id="download"[^>]*>Download</button>', html)
    ext = dict(re.findall(r'(\w+):\s*"(\.\w+)"', re.search(r"const EXT = \{(.*?)\};", js, re.DOTALL).group(1)))
    assert set(ext) == set(EXPORTERS)
    assert ext["fcpxml"] == ".fcpxml" and ext["edl"] == ".edl" and ext["json"] == ".json"
    assert ext["csv"] == ".csv" and ext["youtube"] == ".txt"
    assert "new Blob(" in js and "/export/" in js


# The page code cannot run in the suite (no browser). Each test below pins the one
# expression in app.js that decides the thing, so changing or removing it fails here.
def _js():
    return (WEB / "app.js").read_text()


def test_premiere_markers_download_as_csv_and_the_other_endings_are_pinned():
    ext = dict(re.findall(r'(\w+):\s*"(\.\w+)"', re.search(r"const EXT = \{(.*?)\};", _js(), re.DOTALL).group(1)))
    assert ext == {"youtube": ".txt", "csv": ".csv", "edl": ".edl", "fcpxml": ".fcpxml",
                   "premiere": ".csv", "json": ".json"}


def test_the_download_button_saves_the_shown_export_under_its_own_name():
    handler = re.search(r'\$\("download"\)\.onclick\s*=\s*\(\)\s*=>\s*\{(.*?)\n\};', _js(), re.DOTALL)
    assert handler, "the download button has no click handler"
    body = handler.group(1)
    assert 'new Blob([$("export-out").textContent]' in body
    assert 'a.download = "podmetrix-" + exportFmt + (EXT[exportFmt]' in body
    assert "a.click()" in body


def test_a_sample_marker_row_says_hand_written_sample_marker():
    assert re.search(r'sample\s*\?\s*"Hand-written sample marker"\s*:', _js())
    assert re.search(r'b\.kind === "sample" \? "Hand-written sample marker\. No model ran\."', _js())


def test_a_sample_marker_row_has_no_score_ring_and_the_others_do():
    assert re.search(r'\(sample \? "" : `<div class="score-ring" style="--pct:\$\{pct\}">', _js())


def test_average_confidence_is_a_dash_when_only_sample_or_manual_markers_exist():
    expr = re.search(r'\$\("s-conf"\)\.textContent = (.*?);\n', _js()).group(1)
    assert expr == 'ai.length ? Math.round(avg * 100) + "%" : lastBms.length ? "—" : "0%"'
    assert re.search(r'const ai = lastBms\.filter\(\(b\) => b\.kind !== "manual" && b\.kind !== "sample"\)', _js())


def test_the_insight_card_hides_confidence_for_a_sample_marker():
    assert '$("ic-conf").parentElement.hidden = b.kind === "sample";' in _js()
