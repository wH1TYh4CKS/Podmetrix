"""Transcript model and transcription helpers."""

from __future__ import annotations

import sys

from pydantic import BaseModel


class TranscriptCue(BaseModel):
    start: float
    end: float
    text: str


def window_for(cues: list[TranscriptCue], seg) -> str:
    """Return text of all cues overlapping *seg*, joined by a single space.

    A cue overlaps when ``cue.start < seg.end and cue.end > seg.start``.
    Returns ``""`` when no cue overlaps.  Pure function — no I/O.
    """
    parts: list[str] = []
    for cue in cues:
        if cue.start < seg.end and cue.end > seg.start:
            parts.append(cue.text)
    return " ".join(parts).strip() if parts else ""


MIN_LOOP_RUN = 4

# bump when the transcription recipe changes (VAD, loop filter, defaults) so
# caches written by the old recipe are not silently reused — v2 added VAD +
# `drop_repeat_loops`
TRANSCRIPT_VERSION = 2


def drop_repeat_loops(
    cues: list[TranscriptCue], min_run: int = MIN_LOOP_RUN
) -> list[TranscriptCue]:
    """Drop runs of *min_run*+ consecutive cues carrying identical text.

    Whisper answers long silence by repeating one stock phrase ("Thank you for
    watching.") for as long as the silence lasts — on a 30-min gameplay capture
    that was 133 of 215 cues and 70% of the characters. Nobody says the same
    sentence four times in a row, so a run that long is the loop, and leaving
    it in feeds the highlight model minutes of invented speech to pick from.
    Pure function — no I/O.
    """
    kept: list[TranscriptCue] = []
    run: list[TranscriptCue] = []
    for cue in cues:
        if run and cue.text.strip() == run[0].text.strip():
            run.append(cue)
            continue
        if len(run) < min_run:
            kept.extend(run)
        run = [cue]
    if len(run) < min_run:
        kept.extend(run)
    return kept


def transcribe(
    video_path: str,
    model: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    device_index: int | list[int] = 0,
    vad: bool = True,
    task: str = "transcribe",
) -> list[TranscriptCue]:
    """Transcribe *video_path* via faster-whisper and return cues.

    Model/device are caller-configurable (BYO harness — nothing hardcoded); the
    defaults keep zero-setup working on a plain CPU. ``device_index`` accepts a
    list to spread concurrent transcriptions across multiple GPUs (ctranslate2
    round-robins replicas across the listed indices). Falls back to ``[]`` when
    the package is not installed or transcription fails, so the module remains
    importable without the dependency.

    *vad* gates the audio on detected speech and stops the decoder carrying
    text across gaps, which is where the hallucination loops come from;
    surviving loops are cut by `drop_repeat_loops`. Gameplay footage is mostly
    silence, so this is the normal case, not an edge case.

    *task* is ``transcribe`` (keep the spoken language) or ``translate``
    (English out, whatever went in). For a creator who commentates in a
    non-English language, ``translate`` is usually the better index input even
    though it loses the original wording: everything downstream — the prompt,
    the model's reasoning, the labels an editor reads — is English, and a
    half-recognised Malay line helps nobody. It is a lossy choice, so it is a
    choice, not a default.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        # Say what is missing; blaming the video sends you to the wrong place.
        print(f"transcribe: cannot import faster_whisper: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return []

    try:
        whisper = WhisperModel(
            model, device=device, compute_type=compute_type, device_index=device_index
        )
        segments, _info = whisper.transcribe(
            video_path, vad_filter=vad, condition_on_previous_text=not vad, task=task
        )
        cues = [
            TranscriptCue(start=s.start, end=s.end, text=s.text.strip())
            for s in segments
        ]
        return drop_repeat_loops(cues)
    except Exception as exc:  # noqa: BLE001 - callers cope with an empty transcript
        # Still returns [] so a missing GPU never takes the app down, but the
        # reason has to reach a human: "CUDA out of memory" and "this file has
        # no speech" produce the identical empty list, and a silent one sends
        # you looking at the audio file for a fault that is in the machine.
        print(f"transcribe({video_path!r}) failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return []
