"""A3: the app talks to nobody we didn't declare. No analytics, no phone-home.

Scans Python source for hardcoded hosts and asserts every one is on the
allowlist. If someone adds a new outbound host, this test fails until they
either justify it here or remove it.
"""
import pathlib
import re

SRC = pathlib.Path(__file__).parent.parent / "podmetrix"

# The only hosts Podmetrix may contain:
ALLOWED = {
    "api.openai.com",                 # user's cloud choice, fires only with their key
    "generativelanguage.googleapis.com",  # user's cloud choice (Gemini)
    "127.0.0.1",                      # local uvicorn bind (self)
    "localhost",                      # self
}

HOST_RE = re.compile(r"https?://([a-zA-Z0-9.-]+)")


def test_no_unexpected_hosts():
    found = set()
    for py in SRC.rglob("*.py"):
        for host in HOST_RE.findall(py.read_text()):
            found.add(host)
    unexpected = found - ALLOWED
    assert not unexpected, f"undeclared outbound host(s): {unexpected}"
