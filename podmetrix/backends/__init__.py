"""Vision backend factory — turns a posted config dict into a VisionBackend."""

from podmetrix import config
from podmetrix.backends.cloud import CloudBackend
from podmetrix.backends.local import LocalBackend
from podmetrix.backends.mock import MockBackend


def build_backend(cfg: dict, allow_cloud: bool = False):
    """Build a VisionBackend from a posted config dict.

    Cloud is opt-in per call, and v1 never opts in: mapping a recording is
    something the machine that holds the recording can do by itself, and a
    multi-gigabyte capture is the last thing a creator wants uploaded. The
    cloud path stays wired for the v2 analyzer, where a stronger model has a
    job worth the egress, but it cannot be reached by accident.
    """
    kind = cfg.get("kind")
    if kind == "mock":
        return MockBackend(cfg.get("scores"), cfg.get("replies"))
    if kind == "local":
        return LocalBackend(cfg["base_url"], cfg["model"], cfg.get("api_key"))
    if kind == "cloud":
        if not allow_cloud:
            raise ValueError(
                "cloud backends are off in v1 — Podmetrix maps your recording "
                "locally. Configure a local model endpoint instead."
            )
        # key comes from the request, else from the OS keychain (A2)
        key = cfg.get("api_key") or config.load_secret(config.CLOUD_API_KEY)
        if not key:
            raise ValueError("cloud api key required")
        return CloudBackend(cfg["provider"], key, cfg["model"])
    raise ValueError(f"unknown backend kind: {kind!r}")
