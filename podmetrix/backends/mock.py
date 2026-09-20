"""Mock backend for tests: returns queued scores in order."""

from __future__ import annotations

from podmetrix.backends.base import BackendError


class MockBackend:
    def __init__(
        self,
        scores: list[float] | None = None,
        replies: list[str] | None = None,
    ):
        self._scores = list(scores or [])
        self._replies = list(replies or [])
        self._i = 0
        self._j = 0

    def score(self, frames: list[bytes], transcript: str, criteria: str = "") -> float:
        if self._i >= len(self._scores):
            raise BackendError("MockBackend ran out of queued scores")
        s = self._scores[self._i]
        self._i += 1
        return s

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        if self._j >= len(self._replies):
            raise BackendError("MockBackend ran out of queued replies")
        r = self._replies[self._j]
        self._j += 1
        return r
