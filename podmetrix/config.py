"""Secret storage: environment first, OS keychain second.

The user's cloud API key is *their* secret — never write it to a JSON file or
localStorage. On a desktop install it lives in the OS keychain (`keyring` maps
to Windows Credential Manager / macOS Keychain / libsecret). In a container
there is no keychain, so an environment variable takes precedence and the
keychain path degrades to "no secret" instead of crashing.

`backend` is injectable so tests (and this offline dev box) don't need a real
keychain.
"""

import os

_SERVICE = "Podmetrix"
_ENV_PREFIX = "PODMETRIX_"

# canonical secret names
CLOUD_API_KEY = "cloud_api_key"


class SecretStoreUnavailable(RuntimeError):
    """No writable keychain on this machine — use the environment instead."""


def env_name(name: str) -> str:
    """The environment variable that overrides secret `name`."""
    return _ENV_PREFIX + name.upper()


def _keyring():
    import keyring  # lazy: only needed at runtime on the customer machine

    return keyring


def _keyring_unavailable_errors() -> tuple:
    """Exception types that mean "this machine has no keychain"."""
    errors = [ImportError]
    try:
        from keyring.errors import NoKeyringError

        errors.append(NoKeyringError)
    except ImportError:
        pass
    return tuple(errors)


def _from_env(name: str):
    return os.environ.get(env_name(name)) or None


def _from_keyring(name: str, backend=None):
    try:
        return (backend or _keyring()).get_password(_SERVICE, name)
    except _keyring_unavailable_errors():
        return None


def load_secret(name: str, backend=None):
    """Read a secret: environment wins, then the keychain, else None."""
    return _from_env(name) or _from_keyring(name, backend)


def save_secret(name: str, value: str, backend=None) -> None:
    try:
        (backend or _keyring()).set_password(_SERVICE, name, value)
    except _keyring_unavailable_errors() as e:
        raise SecretStoreUnavailable(
            f"no keychain on this machine — set {env_name(name)} instead"
        ) from e


def _absent_key_errors() -> tuple:
    """Exception types that mean "no such secret" — not a real failure.

    ``KeyError`` covers the injectable test backend; ``PasswordDeleteError``
    covers the real keyring library. Anything else (locked keychain,
    permission denied) should propagate instead of being swallowed.
    """
    errors = [KeyError]
    try:
        from keyring.errors import PasswordDeleteError

        errors.append(PasswordDeleteError)
    except ImportError:
        pass
    return tuple(errors)


def delete_secret(name: str, backend=None) -> None:
    try:
        (backend or _keyring()).delete_password(_SERVICE, name)
    except _absent_key_errors():
        pass  # absent key is not an error
    except _keyring_unavailable_errors():
        pass  # nothing stored here to begin with
