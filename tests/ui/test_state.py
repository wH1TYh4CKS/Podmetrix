from podmetrix.ui.state import Job, purge_stale


def _terminal_job(status: str, age: float) -> Job:
    j = Job()
    j.status = status
    j.created_at -= age
    return j


def test_purge_stale_removes_old_terminal_jobs():
    jobs = {"a": _terminal_job("done", age=999999.0)}
    assert purge_stale(jobs, max_age=100.0) == 1
    assert jobs == {}


def test_purge_stale_keeps_fresh_terminal_jobs():
    jobs = {"a": _terminal_job("done", age=1.0)}
    assert purge_stale(jobs, max_age=100.0) == 0
    assert "a" in jobs


def test_purge_stale_keeps_running_jobs_regardless_of_age():
    jobs = {"a": _terminal_job("running", age=999999.0)}
    assert purge_stale(jobs, max_age=100.0) == 0
    assert "a" in jobs
