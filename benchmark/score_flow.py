"""Score a full-flow run: did the model bookmark what the editor used?

Reads the JSONL from `full_flow`, spends a review-time budget on the model's
highest-scoring bookmarks, and reports the share of EDITOR SCREEN TIME those
bookmarks would have taken the editor to.

Always against two baselines, because absolute coverage means nothing on its
own (learned the hard way — an 87% headline turned out to sit above a 46%
random floor):

  * random   — same number of tiles, drawn uniformly. The floor.
  * audio    — the peak detector at the same budget. The thing to beat.

Usage:
    python -m benchmark.score_flow --flow benchmark/flow-vod-a.jsonl \\
        --weighted benchmark/truth-vod-a-weighted.json \\
        --rms benchmark/.cache/vod-a_rms_1s.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from podmetrix.analyzer.audio import find_peaks, peaks_to_windows, select_within_budget
from benchmark.metrics import overlap_seconds

RANDOM_TRIALS = 300


def load_flow(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def coverage(spans, marks: list[dict], total_edit: float) -> tuple[int, float]:
    """Marks landed on, and their share of the editor's screen time."""
    hit = [
        m
        for m in marks
        if any(overlap_seconds(s, e, m["start"], m["end"]) > 0 for s, e in spans)
    ]
    return len(hit), sum(m["edit_seconds"] for m in hit) / total_edit


def pick_within_budget(rows: list[dict], budget: float, threshold: float = 7.0):
    """Highest-scoring candidates above *threshold* that fit the review budget.

    Runs written before the rubric rewrite carry a `bookmark` boolean; newer
    ones carry only a score, because the keep/drop decision belongs to scoring
    time where it costs nothing to change.
    """
    marked = [
        r
        for r in rows
        if (r.get("score") is not None and r["score"] >= threshold)
        or (r.get("score") is None and r.get("bookmark"))
    ]
    marked.sort(key=lambda r: -(r.get("score") or 0))
    chosen, spent = [], 0.0
    for r in marked:
        length = r["end"] - r["start"]
        if spent + length > budget:
            continue
        chosen.append(r)
        spent += length
    return sorted(chosen, key=lambda r: r["start"])


def precision_report(rows, marks, threshold: float) -> str:
    """Precision of the kept set against the base rate of keeping anything.

    Precision alone flatters a diffuse truth set — when the editor used most of
    the timeline, almost any window "hits". The base rate is what a coin flip
    would score at tile level, so the ratio is the only honest read.
    """
    kept = [r for r in rows if (r.get("score") or 0) >= threshold]
    if not kept:
        return f"  >={threshold:<4.0f} kept   0 — nothing above threshold"
    hits = sum(
        1
        for r in kept
        if any(overlap_seconds(r["start"], r["end"], m["start"], m["end"]) > 0
               for m in marks)
    )
    base_hits = sum(
        1
        for r in rows
        if any(overlap_seconds(r["start"], r["end"], m["start"], m["end"]) > 0
               for m in marks)
    )
    prec, base = hits / len(kept), base_hits / len(rows)
    return (f"  >={threshold:<4.0f} kept {len(kept):>3}/{len(rows)} "
            f"({len(kept) / len(rows):>4.0%})  precision {prec:>5.1%}  "
            f"base {base:>5.1%}  lift x{prec / base if base else 0:.2f}")


def random_baseline(lengths, duration, marks, total_edit, seed=0):
    """Mean and p95 coverage of the same footage placed at random."""
    rng = random.Random(seed)
    sims = []
    for _ in range(RANDOM_TRIALS):
        spans = []
        for length in lengths:
            start = rng.uniform(0, max(duration - length, 1))
            spans.append((start, start + length))
        sims.append(coverage(spans, marks, total_edit)[1])
    return st.mean(sims), sorted(sims)[int(0.95 * len(sims))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True)
    ap.add_argument("--weighted", required=True)
    ap.add_argument("--rms", default=None)
    ap.add_argument("--budget-min", type=float, default=30.0)
    ap.add_argument("--threshold", type=float, default=7.0)
    args = ap.parse_args()

    rows = load_flow(Path(args.flow))
    weighted = json.loads(Path(args.weighted).read_text())
    marks, total_edit = weighted["marks"], weighted["total_edit_seconds"]
    duration = max(r["end"] for r in rows)
    budget = args.budget_min * 60

    print(f"{len(rows)} candidates | {duration / 3600:.1f}h VOD | "
          f"{len(marks)} truth marks\n")
    print("threshold sweep (tile-level precision vs base rate):")
    for t in (5, 6, 7, 8):
        print(precision_report(rows, marks, t))
    print()

    chosen = pick_within_budget(rows, budget, args.threshold)
    spans = [(r["start"], r["end"]) for r in chosen]
    n_hit, cov = coverage(spans, marks, total_edit)
    spent = sum(e - s for s, e in spans) / 60

    mean_rand, p95_rand = random_baseline(
        [e - s for s, e in spans], duration, marks, total_edit
    )

    print(f"MODEL   {len(chosen):>3} bookmarks {spent:>5.1f} min -> "
          f"{cov:>6.1%} ({n_hit}/{len(marks)} moments)")
    print(f"RANDOM  same footage placed randomly    -> "
          f"{mean_rand:>6.1%} (p95 {p95_rand:.1%})")
    print(f"LIFT    x{cov / mean_rand:.2f}" if mean_rand else "LIFT    n/a")

    if args.rms:
        levels = json.loads(Path(args.rms).read_text())
        peaks = find_peaks(levels, quantile=0.99)
        windows = select_within_budget(
            peaks_to_windows(peaks, duration, lead=15, tail=8), budget
        )
        a_hit, a_cov = coverage(
            [(w.start, w.end) for w in windows], marks, total_edit
        )
        a_spent = sum(w.seconds for w in windows) / 60
        print(f"AUDIO   {len(windows):>3} bookmarks {a_spent:>5.1f} min -> "
              f"{a_cov:>6.1%} ({a_hit}/{len(marks)} moments)")

    print("\ntop model bookmarks by score:")
    for r in sorted(chosen, key=lambda r: -(r.get("score") or 0))[:8]:
        landed = any(
            overlap_seconds(r["start"], r["end"], m["start"], m["end"]) > 0
            for m in marks
        )
        flag = "HIT " if landed else "miss"
        print(f"   {flag} {r['start'] / 60:>6.1f}m [{r.get('category')}] "
              f"({r.get('score')}) {r.get('what_happened', '')[:64]}")


if __name__ == "__main__":
    main()
