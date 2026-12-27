"""FastAPI app: analyze jobs, progress (SSE), bookmarks, export."""

from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import threading
import time

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from podmetrix import config
from podmetrix.analyzer.bookmarks import Bookmark
from podmetrix.analyzer.pipeline import analyze, analyze_transcript, run_transcription
from podmetrix.analyzer.progress import Reporter
from podmetrix.analyzer.reel import CLIP_SECONDS, ReelError, build_reel
from podmetrix.backends import build_backend
from podmetrix.export import EXPORTERS
from podmetrix.mapper import bookmarks_from_index, load_index
from podmetrix.ui.state import JOBS, Cancelled, Job, purge_stale

WEB_DIR = pathlib.Path(__file__).parent / "web"
DEMO_DIR = pathlib.Path(__file__).resolve().parent.parent / "demo"
DEMO_NOTE = ("Demo: a hand-written sample index for a 10-second test clip. "
             "No model is running and nothing was analysed.")


app = FastAPI(title="Podmetrix")

# Only answer to the machine's own names. A page on another site that makes the
# browser call this server (DNS rebinding) arrives with a foreign Host header.
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]", "::1"] + [
    h.strip() for h in os.environ.get("PODMETRIX_ALLOWED_HOSTS", "").split(",") if h.strip()
]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def checked_video(path_text: str) -> pathlib.Path:
    """The path as a Path, only if it is a video the server may read.

    Raises HTTPException(400) otherwise. With PODMETRIX_MEDIA_DIR set (the
    container sets it) the file must sit inside that folder after symlinks and
    ".." are resolved; in every case ffprobe must find a video stream, so a text
    file is never stored on a job and never served back.
    """
    import subprocess

    path = pathlib.Path(path_text).expanduser()
    media_dir = os.environ.get("PODMETRIX_MEDIA_DIR")
    if media_dir:
        root = pathlib.Path(media_dir).resolve()
        if not path.resolve().is_relative_to(root):
            raise HTTPException(400, "video is not inside the media folder")
    if not path.is_file():
        raise HTTPException(400, "video not found on this machine")
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, timeout=20, check=True, text=True,
        ).stdout
    except FileNotFoundError:
        raise HTTPException(500, "ffprobe not installed")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise HTTPException(400, "could not read this file as video")
    if "video" not in out:
        raise HTTPException(400, "this file has no video stream")
    return path


def enable_demo() -> str:
    """Register one finished job built from the bundled sample; return its id."""
    job = Job()
    job.status = "done"
    job.created_at = float("inf")  # never purged as stale
    job.video_path = str(DEMO_DIR / "sample.mp4")
    job.bookmarks = bookmarks_from_index(load_index(DEMO_DIR / "index.jsonl"))
    for mark in job.bookmarks:
        mark.kind = "sample"  # hand-written, so the page must not call it detected
    job.report = {"video_title": "Demo sample", "description": DEMO_NOTE}
    JOBS[job.id] = job
    app.state.demo_job_id = job.id
    return job.id


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/config")
def get_config():
    # never return the key itself — only whether one is stored (A2)
    out = {"cloud_key_set": bool(config.load_secret(config.CLOUD_API_KEY))}
    # The address and model the container was started with, so the form opens on them.
    for key, env in (("openai_base_url", "OPENAI_BASE_URL"), ("model", "PODMETRIX_MODEL")):
        if os.environ.get(env):
            out[key] = os.environ[env]
    demo = getattr(app.state, "demo_job_id", None)
    if demo:
        out.update(demo_job_id=demo, demo_note=DEMO_NOTE)
    return out


@app.post("/config")
def save_config(payload: dict):
    key = (payload.get("cloud_api_key") or "").strip()
    try:
        if key:
            config.save_secret(config.CLOUD_API_KEY, key)
        else:
            config.delete_secret(config.CLOUD_API_KEY)
    except config.SecretStoreUnavailable as e:
        raise HTTPException(400, str(e))
    return {"cloud_key_set": bool(key)}


@app.post("/test-backend")
def test_backend(cfg: dict):
    """Cheap reachability check for the configured backend."""
    try:
        if cfg.get("kind") == "local":
            url = cfg["base_url"].rstrip("/") + "/models"
            headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
            httpx.get(url, headers=headers, timeout=10).raise_for_status()
        elif cfg.get("kind") == "cloud":
            build_backend(cfg)  # refuses cloud, as /analyze does
        return {"ok": True}
    except Exception as e:  # noqa: BLE001 - reported to UI
        return {"ok": False, "error": str(e)}


def make_reporter(job: Job) -> Reporter:
    """Wire pipeline callbacks to the job's SSE queue and cancel flag."""

    def on_progress(phase: str, fraction: float) -> None:
        job.phase, job.fraction = phase, fraction
        job.emit("progress", {"phase": phase, "fraction": fraction})

    def on_phase_done(phase: str) -> None:
        job.emit("phase_done", {"phase": phase})

    def on_moment(bookmark) -> None:
        # Keep partials on the job too, so a cancelled run still has results.
        job.bookmarks.append(bookmark)
        job.emit("moment", bookmark.model_dump())

    return Reporter(on_progress, on_phase_done, on_moment, job.cancelled)


def merge_engines(t_bms: list, v_bms: list, window: float = 5.0) -> list:
    """Union transcript and vision bookmarks, dropping vision near-duplicates."""
    t_times = [b.time for b in t_bms]
    merged = list(t_bms)
    for vb in v_bms:
        if not any(abs(vb.time - t) <= window for t in t_times):
            merged.append(vb)
    merged.sort(key=lambda b: b.time)
    return merged


def run_vision(video, backend, threshold, criteria, reporter, cues=None):
    t0 = time.monotonic()
    bms = analyze(
        video, backend, threshold=threshold, criteria=criteria, report=reporter, cues=cues
    )
    reporter.progress("score", 0.5)
    reporter.phase_done("score")
    return bms, round(time.monotonic() - t0, 1)


def run_both(video, backend, threshold, criteria, asr, reporter):
    """Transcript engine first (its moments stream early), then vision."""
    cues = run_transcription(video, asr=asr, report=reporter)
    t_bms, report = analyze_transcript(
        video, backend, criteria=criteria, report=reporter, cues=cues
    )
    v_bms, vision_secs = run_vision(video, backend, threshold, criteria, reporter, cues=cues)
    timing = dict(report.get("timing", {}))
    timing["vision"] = vision_secs
    report["timing"] = timing
    return merge_engines(t_bms, v_bms), report


def job_summary(job: Job) -> dict:
    ai = [b for b in job.bookmarks if b.kind != "manual"]
    avg = sum(b.score for b in ai) / len(ai) if ai else 0.0
    return {"keyMoments": len(job.bookmarks), "avgConfidence": round(avg, 3)}


@app.post("/probe")
def probe(payload: dict):
    """Duration/size/resolution for the file card, via ffprobe (argv, no shell)."""
    import subprocess

    path = checked_video((payload.get("video_path") or "").strip())
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", str(path)],
            capture_output=True, timeout=20, check=True,
        ).stdout
    except FileNotFoundError:
        raise HTTPException(500, "ffprobe not installed")
    except subprocess.CalledProcessError:
        raise HTTPException(400, "could not read this file as video")
    info = json.loads(out)
    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"), {}
    )
    fmt = info.get("format", {})
    return {
        "duration": float(fmt.get("duration", 0) or 0),
        "size": int(fmt.get("size", 0) or 0),
        "width": video_stream.get("width"),
        "height": video_stream.get("height"),
    }


@app.post("/analyze")
def start_analyze(payload: dict):
    purge_stale(JOBS)
    if not isinstance(payload.get("backend"), dict):
        raise HTTPException(
            400, 'the "backend" setting is missing: send the model server to use, '
                 'for example {"kind": "local", "base_url": "...", "model": "..."}'
        )
    try:
        backend = build_backend(payload["backend"])
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
    video = payload.get("video_path")
    if not video:
        raise HTTPException(400, "video_path required")
    video = str(checked_video(video))
    try:
        threshold = float(payload.get("threshold", 0.5))
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(400, "threshold must be a number")
    if not math.isfinite(threshold):
        raise HTTPException(400, "threshold must be a finite number")
    criteria = (payload.get("criteria") or "").strip()
    mode = payload.get("mode", "transcript")
    asr = payload.get("asr")
    if mode not in ("transcript", "vision", "both"):
        raise HTTPException(400, f"unknown mode: {mode!r}")

    job = Job()
    job.video_path = video
    JOBS[job.id] = job
    reporter = make_reporter(job)

    def run():
        try:
            if mode == "transcript":
                job.bookmarks, job.report = analyze_transcript(
                    video, backend, criteria=criteria, asr=asr, report=reporter
                )
            elif mode == "vision":
                job.bookmarks, secs = run_vision(
                    video, backend, threshold, criteria, reporter
                )
                job.report = {"timing": {"vision": secs}}
                if reporter.unscored:
                    job.report["unscored_scenes"] = reporter.unscored
            else:
                job.bookmarks, job.report = run_both(
                    video, backend, threshold, criteria, asr, reporter
                )
            job.status = "done"
            job.emit("done", job_summary(job))
        except Cancelled:
            # Moments already streamed to the client survive the stop.
            job.status = "cancelled"
            job.emit("cancelled", {"momentsKept": len(job.bookmarks)})
        except Exception as e:  # noqa: BLE001 - surfaced to client
            job.status, job.error = "error", str(e)
            job.emit("error_event", {"phase": job.phase, "message": str(e)})

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job.id}


@app.post("/cancel/{job_id}")
def cancel_job(job_id: str):
    """Ask a running job to stop at its next checkpoint (seconds, not phases)."""
    job = _job(job_id)
    job.cancel()
    return {"status": "cancelling"}


def _job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    j = _job(job_id)
    return {"status": j.status, "phase": j.phase, "fraction": j.fraction, "error": j.error}


TERMINAL_EVENTS = ("done", "cancelled", "error_event")
_STATUS_TERMINAL = {"done": "done", "cancelled": "cancelled", "error": "error_event"}


@app.get("/progress/{job_id}")
async def progress(job_id: str):
    """Named-event SSE feed: progress, phase_done, moment, and one terminal event."""

    async def stream():
        job = _job(job_id)
        idle = 0.0
        while True:
            events = job.drain()
            if not events and job.status in _STATUS_TERMINAL:
                # Reconnect after the queue was drained: end from job.status.
                event = _STATUS_TERMINAL[job.status]
                data = {
                    "done": lambda: job_summary(job),
                    "cancelled": lambda: {"momentsKept": len(job.bookmarks)},
                    "error": lambda: {"phase": job.phase, "message": job.error},
                }[job.status]()
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
                return
            for event, data in events:
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
                if event in TERMINAL_EVENTS:
                    return
            if events:
                idle = 0.0
            else:
                idle += 0.25
                if idle >= 15.0:  # comment frame keeps proxies from closing us
                    yield ": keepalive\n\n"
                    idle = 0.0
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/media/{job_id}")
def media(job_id: str):
    """Stream a job's OWN source video (Range-capable via FileResponse).

    Path comes only from the job the user already submitted — never from the
    URL — so this exposes nothing the caller couldn't already read locally.
    """
    j = _job(job_id)
    path = j.video_path
    if not path or not pathlib.Path(path).is_file():
        raise HTTPException(404, "video not available")
    return FileResponse(path)


@app.post("/reel/{job_id}")
def build_reel_route(job_id: str, seconds: float = 60.0):
    """Assemble a highlight reel from the top-scored moments via ffmpeg."""
    j = _job(job_id)
    if not j.video_path or not pathlib.Path(j.video_path).is_file():
        raise HTTPException(404, "video not available")
    try:
        out, clip_count = build_reel(j.video_path, j.bookmarks, seconds=seconds)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except ReelError as e:
        raise HTTPException(500, str(e))
    j.reel_path = str(out)
    return {"ok": True, "clips": clip_count, "seconds": round(clip_count * CLIP_SECONDS, 1)}


@app.get("/reel/{job_id}")
def get_reel(job_id: str):
    j = _job(job_id)
    if not j.reel_path or not pathlib.Path(j.reel_path).is_file():
        raise HTTPException(404, "reel not built")
    return FileResponse(j.reel_path)


@app.get("/bookmarks/{job_id}")
def get_bookmarks(job_id: str):
    j = _job(job_id)
    if j.status == "error":
        raise HTTPException(400, j.error or "analysis failed")
    return [b.model_dump() for b in j.bookmarks]


@app.get("/report/{job_id}")
def get_report(job_id: str):
    j = _job(job_id)
    if j.report is None:
        raise HTTPException(404, "no report for this job")
    return j.report


@app.post("/bookmarks/{job_id}")
def set_bookmarks(job_id: str, bookmarks: list[dict]):
    j = _job(job_id)
    try:
        rows = [Bookmark(**b) for b in bookmarks]
    except ValueError as e:  # pydantic's ValidationError is a ValueError
        raise HTTPException(400, f"bad bookmark row: {e}")
    for b in rows:
        if not all(math.isfinite(v) for v in (b.time, b.score, b.end) if v is not None):
            raise HTTPException(400, "bad bookmark row: time, score and end must be finite")
    j.bookmarks = rows
    return {"ok": True, "count": len(j.bookmarks)}


@app.post("/export/{job_id}")
def export(job_id: str, fmt: str):
    j = _job(job_id)
    if fmt not in EXPORTERS:
        raise HTTPException(400, f"unknown format: {fmt}")
    return PlainTextResponse(EXPORTERS[fmt](j.bookmarks))
