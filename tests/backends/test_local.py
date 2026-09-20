import httpx
import pytest

from podmetrix.backends.base import BackendError
from podmetrix.backends.local import LocalBackend


def _client_returning(content: str):
    def handler(request):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_local_parses_interest():
    b = LocalBackend("http://x/v1", "m", api_key=None,
                     client=_client_returning('{"interest": 0.8}'))
    assert b.score([b"\xff\xd8jpg"], "some transcript") == 0.8


def test_local_unreachable_raises_backenderror():
    def boom(request):
        raise httpx.ConnectError("nope")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    b = LocalBackend("http://x/v1", "m", api_key=None, client=client)
    with pytest.raises(BackendError):
        b.score([b"\xff\xd8jpg"], "t")
