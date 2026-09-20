"""Audio energy envelope — the signal a transcript cannot carry.

A transcript records what was said, not how. Screaming, laughter, a sudden
silence before a reveal and the shout after it are all flat text, and the
taste probes showed that judging flat text is where the engine loses moments
the editor kept.

RMS level per second is cheap (one ffmpeg pass, no model, no GPU) and gives
the analyser two things it otherwise guesses at: where the energy spikes,
and how unusual a spike is for THIS stream. A quiet podcast and a shouting
gameplay stream have different baselines, so peaks are scored in standard
deviations above the video's own median, never against a fixed dB value.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

SILENCE_DB = -91.0  # ffmpeg's floor for a digitally silent window


@dataclass
class AudioPeak:
    """One loud moment: when it happened and how unusual it was."""

    start: float
    end: float
    level_db: float
    z: float  # standard deviations above this video's median level


def rms_levels(path: str, window_seconds: float = 1.0) -> list[float]:
    """Per-window RMS level in dBFS, via a single ffmpeg pass.

    Returns one value per *window_seconds* of the file. Windows that ffmpeg
    reports as digital silence come back at `SILENCE_DB` rather than -inf, so
    downstream statistics stay finite.
    """
    # The resample MUST live inside the filtergraph: `-ar` is an output
    # option applied after filtering, so `asetnsamples` would slice at the
    # source rate and silently produce windows six times shorter than asked.
    rate = 8000
    samples = int(rate * window_seconds)
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "info", "-i", path,
        "-map", "0:a:0",
        "-af", f"aresample={rate},aformat=channel_layouts=mono,"
               f"asetnsamples={samples},astats=metadata=1:reset=1,"
               "ametadata=print:key=lavfi.astats.Overall.RMS_level",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    levels: list[float] = []
    for match in re.finditer(r"RMS_level=(-?[\d.]+|-inf)", proc.stderr):
        raw = match.group(1)
        levels.append(SILENCE_DB if raw == "-inf" else float(raw))
    return levels


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if not ordered:
        return 0.0
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _mad_sigma(values: list[float], centre: float) -> float:
    """Robust spread: median absolute deviation, scaled to a normal sigma.

    A stream has long loud stretches; a plain standard deviation would let
    those inflate the threshold until nothing counts as a peak.
    """
    deviations = [abs(v - centre) for v in values]
    return _median(deviations) * 1.4826 or 1.0


def find_peaks(
    levels: list[float],
    window_seconds: float = 1.0,
    quantile: float = 0.95,
    merge_gap: float = 5.0,
) -> list[AudioPeak]:
    """Contiguous runs of unusually loud audio, merged across short dips.

    The threshold is the video's own *quantile*, not a fixed dB value and not
    a sigma multiple. Broadcast audio is limited: on this VOD the median sits
    at -30 dBFS and the loudest second of 3.7 hours only reaches -12, so the
    top of the distribution is compressed into a few dB and a z-score
    threshold finds nothing at all. A quantile asks the question that
    survives compression — "which seconds are loud *for this video*" — and
    transfers between a shouting stream and a quiet podcast.

    Runs closer together than *merge_gap* become one peak: a reaction is not
    three peaks because the streamer drew breath twice.
    """
    if not levels:
        return []
    centre = _median(levels)
    sigma = _mad_sigma(levels, centre)
    threshold = sorted(levels)[min(int(quantile * len(levels)), len(levels) - 1)]

    loud = [i for i, v in enumerate(levels) if v >= threshold]
    if not loud:
        return []

    peaks: list[AudioPeak] = []
    run_start = run_end = loud[0]
    for i in loud[1:]:
        if (i - run_end) * window_seconds <= merge_gap:
            run_end = i
            continue
        peaks.append(_peak(levels, run_start, run_end, window_seconds, centre, sigma))
        run_start = run_end = i
    peaks.append(_peak(levels, run_start, run_end, window_seconds, centre, sigma))
    return peaks


@dataclass
class PeakWindow:
    """A reviewable span built around one or more peaks."""

    start: float
    end: float
    strength: float  # loudest z inside the window — the ranking key
    peaks: int

    @property
    def seconds(self) -> float:
        return self.end - self.start


def peaks_to_windows(
    peaks: list[AudioPeak],
    duration: float,
    lead: float = 20.0,
    tail: float = 10.0,
    min_seconds: float = 20.0,
    max_seconds: float = 120.0,
) -> list[PeakWindow]:
    """Turn instants into spans a human can actually watch.

    A one-second peak is not a bookmark: the editor needs the run-up that
    caused the reaction and a little of the aftermath. *lead* is longer than
    *tail* on purpose — the setup is what makes a moment legible, while the
    payoff is usually the loud part itself.

    Overlapping expansions merge, so a sustained sequence of shouting becomes
    one bookmark instead of nine. Merged spans are capped at *max_seconds*
    around their strongest peak: without the cap a busy stretch collapses
    into a single ten-minute "moment", which is just scrubbing again.
    """
    if not peaks:
        return []

    spans = [
        (
            max(0.0, p.start - lead),
            min(duration, p.end + tail),
            p.z,
        )
        for p in sorted(peaks, key=lambda p: p.start)
    ]

    windows: list[PeakWindow] = []
    cur_start, cur_end, cur_z = spans[0]
    count = 1
    for start, end, z in spans[1:]:
        if start <= cur_end and (end - cur_start) <= max_seconds:
            cur_end = max(cur_end, end)
            cur_z = max(cur_z, z)
            count += 1
            continue
        windows.append(PeakWindow(cur_start, cur_end, cur_z, count))
        cur_start, cur_end, cur_z, count = start, end, z, 1
    windows.append(PeakWindow(cur_start, cur_end, cur_z, count))

    return [w for w in windows if w.seconds >= min_seconds]


def select_within_budget(
    windows: list[PeakWindow], budget_seconds: float
) -> list[PeakWindow]:
    """Strongest windows that fit the editor's review time, in timeline order.

    The product promise is a time budget ("watch 30 minutes instead of four
    hours"), so selection is a knapsack on review time, greedy by strength.
    Returned in timeline order because that is how the bookmark list is read.
    """
    chosen: list[PeakWindow] = []
    spent = 0.0
    for w in sorted(windows, key=lambda w: -w.strength):
        if spent + w.seconds > budget_seconds:
            continue
        chosen.append(w)
        spent += w.seconds
    return sorted(chosen, key=lambda w: w.start)


def _peak(levels, start_i, end_i, window, centre, sigma) -> AudioPeak:
    """One peak record from a run of loud windows."""
    span = levels[start_i : end_i + 1]
    loudest = max(span)
    return AudioPeak(
        start=start_i * window,
        end=(end_i + 1) * window,
        level_db=round(loudest, 2),
        z=round((loudest - centre) / sigma, 2),
    )
