import httpx

from podmetrix.shell import start_server


def test_server_starts_and_stops():
    h = start_server()
    try:
        r = httpx.get(f"http://127.0.0.1:{h.port}/config", timeout=5)
        assert r.status_code == 200
        assert "cloud_key_set" in r.json()
    finally:
        h.stop()
    # port freed after stop
    with httpx.Client(timeout=1) as c:
        try:
            c.get(f"http://127.0.0.1:{h.port}/config")
            raise AssertionError("server still up after stop")
        except httpx.HTTPError:
            pass
