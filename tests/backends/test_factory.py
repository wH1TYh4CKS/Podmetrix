"""Backend factory — v1 maps locally, so cloud has to be asked for explicitly."""

from typing import Any, cast

import pytest

from podmetrix.backends import build_backend
from podmetrix.backends.local import LocalBackend
from podmetrix.backends.mock import MockBackend

LOCAL = {"kind": "local", "base_url": "http://127.0.0.1:8000/v1", "model": "m"}
CLOUD = {"kind": "cloud", "provider": "openai", "model": "gpt-4o", "api_key": "k"}


def test_local_backend_is_built_from_its_config():
    backend = build_backend(LOCAL)
    assert isinstance(backend, LocalBackend)
    assert backend.model == "m"


def test_mock_backend_is_available_for_tests():
    assert isinstance(build_backend({"kind": "mock"}), MockBackend)


def test_cloud_is_refused_by_default():
    """A multi-gigabyte capture must not leave the box because a field said so."""
    with pytest.raises(ValueError, match="local"):
        build_backend(CLOUD)


def test_cloud_is_reachable_when_explicitly_allowed():
    backend = cast(Any, build_backend(CLOUD, allow_cloud=True))
    assert backend.model == "gpt-4o"


def test_cloud_without_a_key_is_refused_even_when_allowed(monkeypatch):
    monkeypatch.setattr("podmetrix.config.load_secret", lambda *a, **k: None)
    with pytest.raises(ValueError, match="key"):
        build_backend({**CLOUD, "api_key": ""}, allow_cloud=True)


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown backend kind"):
        build_backend({"kind": "telepathy"})
