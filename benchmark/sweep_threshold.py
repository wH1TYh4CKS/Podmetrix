"""Sweep the keep/drop threshold over an existing full-flow run. No GPU.

Generation and selection are separate steps: `full_flow` records a score per
tile, and the decision "is this a bookmark" is a number applied afterwards.
That makes the threshold free to explore — every row below re-reads the same
JSONL, so a sweep costs seconds of CPU instead of an hour of inference.

Each threshold is reported against the random control at ITS OWN footage, not
a fixed one. A high threshold keeps fewer tiles and therefore spends fewer
review minutes, and coverage rises with minutes spent for any method at all;
comparing a 12-minute selection to a 30-minute random baseline would invent
lift out of the budget difference. The baseline reshuffles the exact spans the
threshold chose.

Usage:
    python -m benchmark.sweep_threshold --flow benchmark/flow-vod-a.jsonl \\
        --weighted benchmark/truth-vod-a-weighted.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.harness import truth_health
from benchmark.metrics import overlap_seconds
from benchmark.score_flow import (
    coverage,
    load_flow,
    pick_within_budget,
    random_baseline,
)

THRESHOLDS = (5.0, 6.0, 7.0, 8.0, 9.0)


def tile_precision(rows: list[dict], marks: list[dict], threshold: float) -> dict:
    """Share of kept tiles that touch a truth mark, against the base rate.

    Precision on its own flatters a diffuse truth set — when the editor used
    most of the timeline almost any tile "hits". The ratio to the base rate is
    the only honest read.
    """
    kept = [r for r in rows if (r.get("score") or 0) >= threshold]
    hits = sum(1 for r in kept if _touches(r, marks))
    base_hits = sum(1 for r in rows if _touches(r, marks))
    base = base_hits / len(rows) if rows else 0.0
    prec = hits / len(kept) if kept else 0.0
    return {
        "kept": len(kept),
        "precision": prec,
        "base": base,
        "precision_lift": prec / base if base else 0.0,
    }


def _touches(row: dict, marks: list[dict]) -> bool:
    return any(
        overlap_seconds(row["start"], row["end"], m["start"], m["end"]) > 0
        for m in marks
    )


def sweep_row(rows, marks, total_edit, duration, budget, threshold) -> dict:
    """One threshold: what it keeps, what it spends, what it covers, vs random."""
    chosen = pick_within_budget(rows, budget, threshold)
    spans = [(r["start"], r["end"]) for r in chosen]
    n_hit, cov = coverage(spans, marks, total_edit)
    mean_rand, p95_rand = random_baseline(
        [e - s for s, e in spans], duration, marks, total_edit
    )
    return {
        "threshold": threshold,
        "bookmarks": len(chosen),
        "minutes": sum(e - s for s, e in spans) / 60,
        "moments": n_hit,
        "coverage": cov,
        "random": mean_rand,
        "random_p95": p95_rand,
        "lift": cov / mean_rand if mean_rand else 0.0,
        **tile_precision(rows, marks, threshold),
    }


def print_table(name: str, results: list[dict], total_marks: int) -> None:
    print(f"\n{name}")
    print("  thr  kept  bookmarks   min   coverage  moments   random   lift   "
          "tile-prec (base)")
    for r in results:
        print(f"  {r['threshold']:>3.0f}  {r['kept']:>4}  {r['bookmarks']:>9}  "
              f"{r['minutes']:>5.1f}  {r['coverage']:>8.1%}  "
              f"{r['moments']:>3}/{total_marks:<3}  {r['random']:>6.1%}  "
              f"x{r['lift']:>4.2f}   {r['precision']:>5.1%} "
              f"({r['base']:.1%}, x{r['precision_lift']:.2f})")


def best_by_lift(results: list[dict], budget_min: float) -> dict | None:
    """Highest coverage-lift row that still fills a usable share of the budget.

    Lift climbs as the selection shrinks: two tiles that both land on a moment
    score enormously against a random baseline of two tiles, and cover almost
    nothing. That is a real signal about ranking quality but a bad product
    setting, so rows spending under half the review budget are excluded here
    and shown in the table instead.
    """
    usable = [r for r in results if r["minutes"] >= budget_min / 2]
    return max(usable, key=lambda r: r["lift"]) if usable else None


def best_by_coverage(results: list[dict]) -> dict | None:
    """Most editor screen time covered, whatever it spends."""
    usable = [r for r in results if r["bookmarks"]]
    return max(usable, key=lambda r: r["coverage"]) if usable else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True)
    ap.add_argument("--weighted", required=True)
    ap.add_argument("--budget-min", type=float, default=30.0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rows = load_flow(Path(args.flow))
    weighted = json.loads(Path(args.weighted).read_text())
    marks, total_edit = weighted["marks"], weighted["total_edit_seconds"]
    duration = max(r["end"] for r in rows)
    budget = args.budget_min * 60

    health = truth_health(marks, duration)
    print(f"{Path(args.flow).name}: {len(rows)} tiles | {duration / 3600:.1f}h | "
          f"{len(marks)} marks | budget {args.budget_min:.0f}min")
    print(f"truth: base_rate {health['base_rate']} — {health['verdict']}")

    results = [
        sweep_row(rows, marks, total_edit, duration, budget, t) for t in THRESHOLDS
    ]
    print_table("threshold sweep (budget-capped, random control per row):",
                results, len(marks))

    best = best_by_lift(results, args.budget_min)
    if best:
        print(f"\nbest lift (>= half the budget spent): >={best['threshold']:.0f} -> "
              f"{best['coverage']:.1%} in {best['minutes']:.1f} min "
              f"(x{best['lift']:.2f} vs random)")
    widest = best_by_coverage(results)
    if widest:
        print(f"widest coverage: >={widest['threshold']:.0f} -> "
              f"{widest['coverage']:.1%} in {widest['minutes']:.1f} min "
              f"(x{widest['lift']:.2f})")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"flow": args.flow, "budget_min": args.budget_min,
             "truth_health": health, "rows": results}, indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
