"""Does audio energy find the editor's moments? Zero LLM, zero GPU.

The taste probes showed the transcript judge is the weak link. Before
bundling more signals into a model call, the signals themselves should be
shown to carry information — otherwise the bundle is just a longer prompt.

Audio peaks are compared against the weighted truth marks and against
length-matched random decoys, exactly like the taste probes: what matters is
the SEPARATION, because a threshold loose enough to hit every truth mark
also hits every decoy.

Reported per quantile:
  * mark hit rate     — truth marks containing at least one peak
  * decoy hit rate    — random spans containing at least one peak
  * weighted coverage — share of EDITOR SCREEN TIME whose mark has a peak
  * budget            — total peak time, i.e. what this signal alone would
                        put in front of the editor

Usage:
    python -m benchmark.audio_signal_check
"""

from __future__ import annotations

import json
import random
from math import comb
from pathlib import Path

from podmetrix.analyzer.audio import find_peaks
from benchmark.metrics import overlap_seconds
from benchmark.taste_probe import DECOY_SEED, build_decoys
from benchmark.weighted_coverage import VOD, cached_cues

HERE = Path(__file__).resolve().parent
RMS_CACHE = HERE / ".cache" / "vod-a_rms_1s.json"
WEIGHTED = HERE / "truth-vod-a-weighted.json"

QUANTILES = [0.90, 0.95, 0.98, 0.99]


def fisher_one_sided(a: int, b: int, c: int, d: int) -> float:
    """P(as extreme or more), hypergeometric — same test as the taste probes."""
    n, r1, c1 = a + b + c + d, a + b, a + c
    return sum(
        comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)
        for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1)
        if x >= a
    )


def has_peak(span: dict, peaks) -> bool:
    """Whether any peak falls inside a span."""
    return any(
        overlap_seconds(span["start"], span["end"], p.start, p.end) > 0 for p in peaks
    )


def main() -> None:
    levels = json.loads(RMS_CACHE.read_text())
    weighted = json.loads(WEIGHTED.read_text())
    marks = weighted["marks"]
    total_edit = weighted["total_edit_seconds"]

    cues = cached_cues(VOD)
    duration = max(c.end for c in cues)
    decoys = build_decoys(marks, duration, random.Random(DECOY_SEED))

    print(f"{len(marks)} truth marks, {len(decoys)} decoys, "
          f"{duration / 3600:.1f}h VOD\n")
    print(f"{'quantile':<10}{'peaks':<8}{'budget':<12}{'marks hit':<12}"
          f"{'decoys hit':<12}{'p':<9}{'weighted coverage'}")

    for q in QUANTILES:
        peaks = find_peaks(levels, quantile=q)
        budget = sum(p.end - p.start for p in peaks)
        hit_marks = [m for m in marks if has_peak(m, peaks)]
        hit_decoys = [d for d in decoys if has_peak(d, peaks)]
        weight = sum(m["edit_seconds"] for m in hit_marks)
        p = fisher_one_sided(
            len(hit_marks),
            len(marks) - len(hit_marks),
            len(hit_decoys),
            len(decoys) - len(hit_decoys),
        )
        print(
            f"{q:<10.2f}{len(peaks):<8}{budget / 60:>5.1f} min   "
            f"{len(hit_marks):>2}/{len(marks):<9}{len(hit_decoys):>2}/{len(decoys):<9}"
            f"{p:<9.3f}{weight / total_edit:>10.1%}"
        )


if __name__ == "__main__":
    main()
