"""`podmetrix-serve --demo`: a recorded sample, no model, no GPU."""

import pytest
from fastapi.testclient import TestClient

from podmetrix import serve
from podmetrix.ui import server


@pytest.fixture
def demo_client():
    job_id = server.enable_demo()
    yield TestClient(server.app), job_id
    server.JOBS.pop(job_id, None)


def test_demo_flag_is_parsed():
    assert serve.parse_args(["--demo"]).demo is True
    assert serve.parse_args([]).demo is False


def test_config_names_the_demo_job_only_in_demo_mode(demo_client):
    client, job_id = demo_client
    assert client.get("/config").json()["demo_job_id"] == job_id


def test_demo_shows_markers_with_a_dull_stretch_and_sane_scores(demo_client):
    client, job_id = demo_client
    marks = client.get(f"/bookmarks/{job_id}").json()
    assert marks
    assert all(0.0 <= m["score"] <= 1.0 for m in marks)
    assert any("nothing happens" in m["title"] or "nothing happens" in m["reason"] for m in marks)


def test_demo_serves_its_clip_and_exports(demo_client):
    client, job_id = demo_client
    assert client.get(f"/media/{job_id}").status_code == 200
    out = client.post(f"/export/{job_id}", params={"fmt": "youtube"})
    assert out.status_code == 200 and "0:00" in out.text


def test_demo_markers_are_labelled_as_a_hand_written_sample_not_as_detected(demo_client):
    client, job_id = demo_client
    marks = client.get(f"/bookmarks/{job_id}").json()
    assert marks and all(m["kind"] == "sample" for m in marks)
