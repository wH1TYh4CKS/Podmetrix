"""In-memory job state for the analyze pipeline."""

from __future__ import annotations

import queue
import threading
import time
import uuid

from podmetrix.analyzer.progress import Cancelled  # re-exported for the server

__all__ = ["JOBS", "Cancelled", "Job"]


class Job:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.status = "running"  # running | done | error | cancelled
        self.phase = "scene"
        self.fraction = 0.0
        self.bookmarks: list = []
        self.error: str | None = None
        self.video_path: str | None = None
        self.report: dict | None = None
        self.reel_path: str | None = None
        self.events: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self.created_at = time.monotonic()

    # -- event stream: worker thread produces, SSE endpoint consumes ----

    def emit(self, event: str, data: dict | None = None) -> None:
        self.events.put((event, data or {}))

    def drain(self) -> list[tuple[str, dict]]:
        """Take every event queued so far, without blocking."""
        out: list[tuple[str, dict]] = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    # -- cancellation --------------------------------------------------

    def cancel(self) -> None:
        self._cancel.set()

    def cancelled(self) -> bool:
        return self._cancel.is_set()


def purge_stale(jobs: dict[str, Job], max_age: float = 21600.0) -> int:
    """Drop terminal jobs older than max_age (default 6h). Returns count removed."""
    now = time.monotonic()
    stale = [
        job_id for job_id, job in jobs.items()
        if job.status in ("done", "error", "cancelled") and (now - job.created_at) > max_age
    ]
    for job_id in stale:
        del jobs[job_id]
    return len(stale)


JOBS: dict[str, Job] = {}
