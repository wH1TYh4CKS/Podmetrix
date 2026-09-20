"""Screen a raw+edit pair in ~30 seconds, before spending GPU on whisper.

Two candidate pairs in a row turned out to be contiguous EXCERPTS uploaded as
separate videos — someone clipped minutes 5-29 and posted it. Each cost a
whisper transcription of a full VOD (and a vLLM stop/start) to discover
something audible in the waveform alone.

An excerpt has ONE constant time offset from its source, so its loudness
envelope matches the source's at a single lag. A real edit jumps between
distant parts of the source, so no single lag explains it.

This correlates the two RMS envelopes (ffmpeg only — no model, no GPU, no
transcription) and reports the best lag and how well it explains the edit.

    excerpt : one lag explains nearly everything -> reject
    edit    : no lag explains much               -> worth transcribing

Usage:
    python -m benchmark.pair_screen --vod path/to/vod --edit path/to/edit
"""

from __future__ import annotations

import argparse

from podmetrix.analyzer.audio import rms_levels

EXCERPT_CORRELATION = 0.75


def _centre(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def best_lag_correlation(edit: list[float], vod: list[float], step: int = 1):
    """Best Pearson correlation of the edit envelope against any VOD offset.

    Returns (correlation, lag_seconds). Both envelopes are mean-centred, so
    this measures shape agreement rather than absolute loudness — a re-encoded
    upload at a different gain still matches its source.
    """
    if len(edit) > len(vod):
        return 0.0, 0
    e = _centre(edit)
    e_norm = sum(x * x for x in e) ** 0.5 or 1.0

    best = (0.0, 0)
    for lag in range(0, len(vod) - len(e) + 1, step):
        window = vod[lag : lag + len(e)]
        w = _centre(window)
        w_norm = sum(x * x for x in w) ** 0.5 or 1.0
        r = sum(a * b for a, b in zip(e, w)) / (e_norm * w_norm)
        if r > best[0]:
            best = (r, lag)
    return best


def screen(vod_path: str, edit_path: str, step: int = 2) -> dict:
    """Verdict on whether this pair carries editorial selection."""
    vod = rms_levels(vod_path)
    edit = rms_levels(edit_path)
    # A coarse pass over every `step` seconds is enough: an excerpt's peak is
    # broad, and we only need to know whether one exists at all.
    r, lag = best_lag_correlation(edit, vod, step=step)
    is_excerpt = r >= EXCERPT_CORRELATION
    return {
        "vod_minutes": round(len(vod) / 60, 1),
        "edit_minutes": round(len(edit) / 60, 1),
        "best_correlation": round(r, 3),
        "best_lag_minutes": round(lag / 60, 2),
        "verdict": "EXCERPT — reject" if is_excerpt else "looks like a real edit",
        "usable": not is_excerpt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--step", type=int, default=2, help="lag stride in seconds")
    args = ap.parse_args()

    result = screen(args.vod, args.edit, step=args.step)
    for key, value in result.items():
        print(f"{key:>18}: {value}")


if __name__ == "__main__":
    main()
