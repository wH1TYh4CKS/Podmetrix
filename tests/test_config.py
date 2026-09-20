"""A2: secret roundtrip via an injected keyring backend (no real keychain)."""
from podmetrix import config


class FakeKeyring:
    """Minimal in-memory keyring.set/get/delete_password stand-in."""

    def __init__(self):
        self.store = {}

    def set_password(self, service, name, value):
        self.store[(service, name)] = value

    def get_password(self, service, name):
        return self.store.get((service, name))

    def delete_password(self, service, name):
        del self.store[(service, name)]  # raises KeyError if absent, like keyring


def test_save_load_roundtrip():
    kr = FakeKeyring()
    config.save_secret(config.CLOUD_API_KEY, "sk-secret-123", backend=kr)
    assert config.load_secret(config.CLOUD_API_KEY, backend=kr) == "sk-secret-123"


def test_load_missing_returns_none():
    assert config.load_secret("never-set", backend=FakeKeyring()) is None


def test_delete_absent_is_silent():
    config.delete_secret("never-set", backend=FakeKeyring())  # must not raise


def test_delete_removes():
    kr = FakeKeyring()
    config.save_secret("k", "v", backend=kr)
    config.delete_secret("k", backend=kr)
    assert config.load_secret("k", backend=kr) is None
