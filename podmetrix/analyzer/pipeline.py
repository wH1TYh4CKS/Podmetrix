import time
from pathlib import Path

from podmetrix.analyzer.bookmarks import Bookmark
from podmetrix.analyzer.frames import sample_frames
from podmetrix.analyzer.highlights import (
    pick_highlights,
    pick_highlights_windowed,
    should_chunk,
)
from podmetrix.analyzer.media import media_duration
from podmetrix.analyzer.progress import Reporter
from podmetrix.analyzer.scenes import detect_scenes
from podmetrix.analyzer.segments import Segment
from podmetrix.analyzer.transcript import TranscriptCue, transcribe, window_for
from podmetrix.backends.base import BackendError

SCORE_ATTEMPTS = 2  # one try and one retry per scene


def merge_bookmarks(
    kept: list[tuple[Segment, float, str]], gap: float = 15.0
) -> list[Bookmark]:
    """Merge kept segments that fall within *gap* seconds of each other.

    Fast-cut footage (gameplay HUD flashes, particle effects) fragments a
    single real moment into many short scenes; scoring each independently
    then only merging exact-adjacent runs (the old 0.05s tolerance) left
    one fight as a dozen+ near-duplicate bookmarks. *gap* is the max silence
    between kept scenes still considered "the same moment" — wide enough to
    span mid-sequence scenes the model scored below threshold.
    Each merged bookmark uses the start of the run, the title of the first
    segment, and the max score across the run.
    """
    if not kept:
        return []

    bookmarks: list[Bookmark] = []
    run_start = kept[0][0].start
    run_title = kept[0][2]
    run_max_score = kept[0][1]
    run_end = kept[0][0].end

    for seg, score, title in kept[1:]:
        if seg.start <= run_end + gap:
            run_end = seg.end
            run_max_score = max(run_max_score, score)
        else:
            bookmarks.append(Bookmark(time=run_start, title=run_title, score=run_max_score))
            run_start = seg.start
            run_title = title
            run_max_score = score
            run_end = seg.end

    bookmarks.append(Bookmark(time=run_start, title=run_title, score=run_max_score))
    return bookmarks


def run_transcription(
    video_path: str, asr: dict | None = None, report: Reporter | None = None
) -> list[TranscriptCue]:
    """Transcribe once, as its own reported phase.

    Callers that need the transcript for two engines (mode "both") pass the
    result to both, so a long video is never transcribed twice.
    """
    report = report or Reporter()
    asr = asr or {}
    report.progress("transcribe", 0.0)
    cues = transcribe(
        video_path,
        model=asr.get("model", "small"),
        device=asr.get("device", "cpu"),
        compute_type=asr.get("compute_type", "int8"),
        device_index=asr.get("device_index", 0),
    )
    report.phase_done("transcribe")
    return cues


def _detect_scenes_phase(video_path: str, report: Reporter) -> list[Segment]:
    report.progress("scene", 0.0)
    scenes = detect_scenes(video_path)
    report.phase_done("scene")
    return scenes


def _scene_title(text: str) -> str:
    return text.split(". ")[0][:60] if text else "Highlight"


def analyze(
    video_path: str,
    backend,
    threshold: float = 0.5,
    criteria: str = "",
    report: Reporter | None = None,
    cues: list[TranscriptCue] | None = None,
) -> list[Bookmark]:
    """Run the vision pipeline over *video_path*.

    Detects scenes, scores each via *backend*, and merges highlights above
    *threshold* into bookmarks. *criteria* is the active profile's description
    of what to clip. Progress, streamed moments, and cancellation all go
    through *report*; *cues* reuses a transcript the caller already has.
    """
    report = report or Reporter()
    scenes = _detect_scenes_phase(video_path, report)
    if cues is None:
        cues = run_transcription(video_path, report=report)

    kept: list[tuple[Segment, float, str]] = []
    for i, scene in enumerate(scenes):
        report.check()
        frames = sample_frames(video_path, scene)
        text = window_for(cues, scene)
        score = None
        for _ in range(SCORE_ATTEMPTS):
            try:
                score = backend.score(frames, text, criteria)
                break
            except BackendError:
                continue
        if score is None:
            # One off-format reply must not throw away the other scenes.
            report.unscored.append(scene.start)
            report.progress("vision", (i + 1) / len(scenes))
            continue

        if score >= threshold:
            title = _scene_title(text)
            kept.append((scene, score, title))
            # Stream it now — the final list is the merged one, sent on done.
            report.moment(Bookmark(time=scene.start, title=title, score=score))

        report.progress("vision", (i + 1) / len(scenes) if scenes else 1.0)

    report.phase_done("vision")
    return merge_bookmarks(kept)


def _report_from_highlights(data: dict, elapsed: float) -> dict:
    return {
        "video_title": data.get("video_title", ""),
        "game": data.get("game"),
        "description": data.get("description", ""),
        "chapters": data.get("chapters", []),
        "short": data.get("short"),
        "thumbnail_prompt": data.get("thumbnail_prompt", ""),
        "timing": {"transcript": round(elapsed, 1)},
    }


def _bookmarks_from_highlights(data: dict, duration: float | None = None) -> list[Bookmark]:
    bookmarks: list[Bookmark] = []
    for h in data.get("highlights", []):
        if duration is not None and h["start"] > duration:
            continue  # a time beyond the end of the video is a guess
        bookmarks.append(
            Bookmark(
                time=float(h["start"]),
                end=float(h["end"]) if h.get("end") is not None else None,
                title=str(h.get("title") or "highlight"),
                reason=str(h.get("reason") or ""),
                score=1.0,
                kind="ai",
            )
        )
    return bookmarks


def analyze_transcript(
    video_path: str,
    backend,
    criteria: str = "",
    asr: dict | None = None,
    report: Reporter | None = None,
    cues: list[TranscriptCue] | None = None,
) -> tuple[list[Bookmark], dict]:
    """Fast transcript-only engine — one text call over the whole transcript."""
    t0 = time.monotonic()
    report = report or Reporter()
    if cues is None:
        cues = run_transcription(video_path, asr=asr, report=report)
    if not cues:
        # empty transcript = model would hallucinate highlights from nothing
        raise RuntimeError(
            "transcription produced no text — check the video path, its audio "
            "track, and that faster-whisper is installed"
        )
    report.check()
    report.progress("score", 0.1)
    duration = media_duration(video_path) or cues[-1].end
    name = Path(video_path).stem
    if should_chunk(cues):
        data = pick_highlights_windowed(
            cues, backend, duration, name, criteria, report=report
        )
    else:
        data = pick_highlights(cues, backend, duration, name, criteria)
    bookmarks = _bookmarks_from_highlights(data, duration)
    for bm in bookmarks:
        report.moment(bm)
    report.phase_done("score")
    return bookmarks, _report_from_highlights(data, time.monotonic() - t0)
