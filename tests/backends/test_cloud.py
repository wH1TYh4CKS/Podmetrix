import httpx
import pytest

from podmetrix.backends.base import BackendError
from podmetrix.backends.cloud import CloudBackend


def _client(status: int, json_body: dict):
    def handler(request):
        return httpx.Response(status, json=json_body)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_ok():
    body = {"choices": [{"message": {"content": '{"interest": 0.7}'}}]}
    b = CloudBackend("openai", "key", "gpt-4o", client=_client(200, body))
    assert b.score([b"\xff\xd8j"], "t") == 0.7


def test_gemini_ok():
    body = {"candidates": [{"content": {"parts": [{"text": '{"interest": 0.6}'}]}}]}
    b = CloudBackend("gemini", "key", "gemini-1.5-flash", client=_client(200, body))
    assert b.score([b"\xff\xd8j"], "t") == 0.6


def test_invalid_key_raises_backenderror():
    b = CloudBackend("openai", "bad", "gpt-4o",
                     client=_client(401, {"error": {"message": "invalid key"}}))
    with pytest.raises(BackendError) as e:
        b.score([b"\xff\xd8j"], "t")
    assert "invalid key" in str(e.value)
