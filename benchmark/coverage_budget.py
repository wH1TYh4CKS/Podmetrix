"""The product claim, measured: watch N minutes instead of the whole VOD.

`audio_signal_check` showed peaks land on the editor's moments. But a peak is
an instant, and an instant is not reviewable — the claim only means something
once peaks become watchable windows and those windows fit a time budget.

This sweeps the window-building parameters and reports, for each review
budget, the share of EDITOR SCREEN TIME the editor would have been taken to.
That is the sellable number: "spend 30 minutes, see X% of what you would have
cut anyway."

Usage:
    python -m benchmark.coverage_budget
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.metrics import overlap_seconds
from benchmark.weighted_coverage import VOD, cached_cues
from podmetrix.analyzer.audio import find_peaks, peaks_to_windows, select_within_budget

HERE = Path(__file__).resolve().parent
RMS_CACHE = HERE / ".cache" / "vod-a_rms_1s.json"
WEIGHTED = HERE / "truth-vod-a-weighted.json"

QUANTILES = [0.95, 0.97, 0.98, 0.99]
PADDINGS = [(15.0, 8.0), (20.0, 10.0), (30.0, 15.0)]
BUDGETS_MIN = [15, 20, 30, 45]


def coverage(windows, marks: list[dict], total_edit: float) -> tuple[int, float]:
    """Marks landed on, and their share of the editor's screen time."""
    hit = [
        m
        for m in marks
        if any(overlap_seconds(w.start, w.end, m["start"], m["end"]) > 0 for w in windows)
    ]
    return len(hit), sum(m["edit_seconds"] for m in hit) / total_edit


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rms", default=str(RMS_CACHE))
    ap.add_argument("--weighted", default=str(WEIGHTED))
    ap.add_argument("--vod", default=str(VOD))
    args = ap.parse_args()

    levels = json.loads(Path(args.rms).read_text())
    weighted = json.loads(Path(args.weighted).read_text())
    marks, total_edit = weighted["marks"], weighted["total_edit_seconds"]
    duration = max(c.end for c in cached_cues(Path(args.vod)))

    print(f"VOD {duration / 3600:.1f}h | {len(marks)} truth marks | "
          f"{total_edit:.0f}s of attributed editor screen time\n")

    best = None
    for q in QUANTILES:
        peaks = find_peaks(levels, quantile=q)
        for lead, tail in PADDINGS:
            windows = peaks_to_windows(peaks, duration, lead=lead, tail=tail)
            full = sum(w.seconds for w in windows)
            row = [f"q{q:.2f} +{lead:.0f}/-{tail:.0f}  {len(windows):>3} win "
                   f"({full / 60:>5.1f} min all)"]
            for budget in BUDGETS_MIN:
                chosen = select_within_budget(windows, budget * 60)
                n, cov = coverage(chosen, marks, total_edit)
                spent = sum(w.seconds for w in chosen) / 60
                row.append(f"{budget}m: {cov:>5.1%} ({n:>2}/{len(marks)}, {spent:.0f}m)")
                if budget <= 30 and (best is None or cov > best[0]):
                    best = (cov, q, lead, tail, budget, n, spent, len(chosen))
            print("   ".join(row))

    assert best is not None, "no window set fits the review budget"
    cov, q, lead, tail, budget, n, spent, count = best
    print(
        f"\nbest within a 30-minute review budget:\n"
        f"   quantile {q}, lead {lead:.0f}s / tail {tail:.0f}s\n"
        f"   {count} bookmarks, {spent:.1f} min of footage "
        f"({spent * 60 / duration:.1%} of the VOD)\n"
        f"   covers {cov:.1%} of the editor's screen time ({n}/{len(marks)} moments)"
    )


if __name__ == "__main__":
    main()
