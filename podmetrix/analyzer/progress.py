"""Pipeline → UI channel: phase progress, early moments, cancel checks.

The pipeline never talks to FastAPI or the browser directly; it reports through
a Reporter, which the server wires to a job's SSE queue. A default Reporter is
inert, so pipeline functions stay callable from tests and the CLI.
"""

from __future__ import annotations

from collections.abc import Callable

# Phases the UI knows about. The frontend weights them per mode to compute one
# honest overall percentage.
PHASES = ("scene", "transcribe", "vision", "score")


class Cancelled(Exception):
    """Raised inside the pipeline when the user cancelled the job."""


class Reporter:
    def __init__(
        self,
        on_progress: Callable[[str, float], None] | None = None,
        on_phase_done: Callable[[str], None] | None = None,
        on_moment: Callable[[object], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._on_progress = on_progress
        self._on_phase_done = on_phase_done
        self._on_moment = on_moment
        self._is_cancelled = is_cancelled
        self.unscored: list[float] = []  # start of each scene the model never scored

    def progress(self, phase: str, fraction: float) -> None:
        """Report *fraction* (0..1) of work done inside *phase*."""
        if self._on_progress:
            self._on_progress(phase, max(0.0, min(1.0, fraction)))

    def phase_done(self, phase: str) -> None:
        if self._on_phase_done:
            self._on_phase_done(phase)

    def moment(self, bookmark) -> None:
        """Publish a highlight the moment it is found, before the job ends."""
        if self._on_moment:
            self._on_moment(bookmark)

    def check(self) -> None:
        """Cancel checkpoint — call between work units, not between phases."""
        if self._is_cancelled and self._is_cancelled():
            raise Cancelled()
