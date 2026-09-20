"""Score a prompt arm across several videos at once, with honest error bars.

Every measurement on 2026-08-16 died the same way: one video, 24 truth marks,
and an error bar wider than any effect worth finding. Tightening the review
budget raised the ceiling and raised the noise with it, so nothing separated.

The fix is not a cleverer statistic, it is more evidence. This scores each
video on its own terms and averages, which is the only move that reduces noise
rather than trading it around:

  * **Per-video, then averaged.** A pooled tile list would let the longest
    video decide the answer. vod-a has 148 tiles to vod-b's 117 and a
    ceiling nearly twice as high; pooling tiles would quietly weight the
    result towards gaming.
  * **Budget scaled to video length.** A flat 30-minute budget is a different
    question on a 3.7h video than a 2.9h one. Budget is set as a share of the
    recording so "how much review time did the editor save" means the same
    thing on both.
  * **Paired bootstrap.** Arms are compared on the *same* resampled tiles, so
    the comparison is not fighting the variance of the tile draw itself. The
    per-video resamples are drawn independently and averaged the same way the
    point estimate is.
  * **Ceiling reported next to every number.** A raw lift is uninterpretable
    without knowing what perfect would have scored — 2.0x is mediocre against a
    ceiling of 4.0 and near-perfect against 2.1.

Videos whose truth cannot support a comparison are excluded here rather than
folded in with a caveat: podcast's 3 marks put 78% of the weight on one moment,
so including it would let a single coin flip move the headline.

Usage:
    python -m benchmark.pooled_score --runs retest-qj:vod-a retest-vod-b:vod-b
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from benchmark.prompt_headroom import spearman, tile_edit_seconds
from benchmark.score_flow import coverage, pick_within_budget, random_baseline

HERE = Path(__file__).resolve().parent

BUDGET_SHARE = 0.14   # review time as a share of the recording (~30min on 3.7h)
THRESHOLD = 5.0       # low: selection is by rank within budget, not by cutoff
BOOTSTRAP_TRIALS = 300


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def budget_for(rows: list[dict]) -> float:
    """Review seconds allowed on this video: a fixed share of its length."""
    return max(r["end"] for r in rows) * BUDGET_SHARE


def lift(rows: list[dict], marks: list[dict], total_edit: float,
         budget: float) -> float:
    """Editor screen time reached, over what the same footage placed at random reaches."""
    chosen = pick_within_budget(rows, budget, THRESHOLD)
    if not chosen:
        return 0.0
    spans = [(r["start"], r["end"]) for r in chosen]
    _, cov = coverage(spans, marks, total_edit)
    duration = max(r["end"] for r in rows)
    mean_rand, _ = random_baseline(
        [e - s for s, e in spans], duration, marks, total_edit
    )
    return cov / mean_rand if mean_rand else 0.0


def ceiling(rows: list[dict], marks: list[dict], total_edit: float,
            budget: float) -> float:
    """Lift of a picker that already knows the answers — the best score reachable."""
    order = sorted(rows, key=lambda r: -tile_edit_seconds(r, marks))
    chosen, spent = [], 0.0
    for r in order:
        length = r["end"] - r["start"]
        if spent + length > budget:
            continue
        chosen.append(r)
        spent += length
    if not chosen:
        return 0.0
    spans = [(r["start"], r["end"]) for r in chosen]
    _, cov = coverage(spans, marks, total_edit)
    duration = max(r["end"] for r in rows)
    mean_rand, _ = random_baseline(
        [e - s for s, e in spans], duration, marks, total_edit
    )
    return cov / mean_rand if mean_rand else 0.0


def ranking(rows: list[dict], marks: list[dict]) -> float:
    """Rank correlation of tile score against the editor's screen time.

    Budget-free, so unlike lift it does not move when the budget does — which
    makes it the more comparable number across videos of different lengths.
    """
    scored = [r for r in rows if r.get("score") is not None]
    if len(scored) < 3:
        return 0.0
    return spearman(
        [r["score"] for r in scored], [tile_edit_seconds(r, marks) for r in scored]
    )


def video_truth(name: str) -> tuple[list[dict], float]:
    data = json.loads((HERE / f"truth-{name}-weighted.json").read_text())
    return data["marks"], data["total_edit_seconds"]


def arm_across_videos(arm: str, runs: list[tuple[Path, str]]) -> dict | None:
    """One arm's per-video results and their average."""
    per_video = {}
    for run_dir, video in runs:
        path = run_dir / f"{arm}.jsonl"
        if not path.exists():
            return None
        rows = load_rows(path)
        if not rows:
            return None
        marks, total = video_truth(video)
        budget = budget_for(rows)
        per_video[video] = {
            "lift": lift(rows, marks, total, budget),
            "ceiling": ceiling(rows, marks, total, budget),
            "ranking": ranking(rows, marks),
            "tiles": len(rows),
            "budget_min": budget / 60,
        }
    return {
        "per_video": per_video,
        "lift": st.mean(v["lift"] for v in per_video.values()),
        "ranking": st.mean(v["ranking"] for v in per_video.values()),
        "ceiling": st.mean(v["ceiling"] for v in per_video.values()),
    }


def paired_bootstrap(arm_a: str, arm_b: str, runs, seed: int = 0) -> dict:
    """Distribution of (arm_a - arm_b), resampling tiles per video, paired.

    Both arms see the same resampled tile indexes on the same video, so the
    draw cancels out of the difference and what is left is the arms.
    """
    rng = random.Random(seed)
    loaded = []
    for run_dir, video in runs:
        a, b = load_rows(run_dir / f"{arm_a}.jsonl"), load_rows(run_dir / f"{arm_b}.jsonl")
        marks, total = video_truth(video)
        loaded.append((a, b, marks, total, budget_for(a)))

    d_lift, d_rank = [], []
    for _ in range(BOOTSTRAP_TRIALS):
        ls, rs = [], []
        for a, b, marks, total, budget in loaded:
            idx = [rng.randrange(len(a)) for _ in range(len(a))]
            sa, sb = [a[i] for i in idx], [b[i] for i in idx]
            ls.append(lift(sa, marks, total, budget) - lift(sb, marks, total, budget))
            rs.append(ranking(sa, marks) - ranking(sb, marks))
        d_lift.append(st.mean(ls))
        d_rank.append(st.mean(rs))
    d_lift.sort()
    d_rank.sort()
    lo, hi = int(0.025 * BOOTSTRAP_TRIALS), int(0.975 * BOOTSTRAP_TRIALS) - 1
    return {
        "lift_ci": (d_lift[lo], d_lift[hi]),
        "ranking_ci": (d_rank[lo], d_rank[hi]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=["retest-qj:vod-a",
                                                  "retest-vod-b:vod-b"],
                    help="dir:truthname pairs")
    ap.add_argument("--arms", default="P0,P1,P2,P3,P4")
    ap.add_argument("--baseline", default="P0")
    args = ap.parse_args()

    runs = []
    for spec in args.runs:
        d, video = spec.split(":")
        runs.append((HERE / d, video))

    results = {}
    for arm in args.arms.split(","):
        r = arm_across_videos(arm, runs)
        if r:
            results[arm] = r

    if not results:
        print("no complete arms yet")
        return 1

    videos = [v for _, v in runs]
    print(f"videos: {', '.join(videos)}")
    for _, v in runs:
        any_arm = next(iter(results.values()))
        pv = any_arm["per_video"][v]
        print(f"  {v:<14} {pv['tiles']:>3} tiles, {pv['budget_min']:.0f} min budget, "
              f"ceiling x{pv['ceiling']:.2f}")

    head = "  ".join(f"{v[:9]:>9}" for v in videos)
    print(f"\n{'arm':<5} {head}  {'AVG lift':>9} {'% ceil':>7} {'AVG rank':>9}")
    for arm, r in results.items():
        cells = "  ".join(f"{r['per_video'][v]['lift']:>8.2f}x" for v in videos)
        print(f"{arm:<5} {cells}  {r['lift']:>8.2f}x "
              f"{r['lift'] / r['ceiling']:>6.0%} {r['ranking']:>9.3f}")

    base = args.baseline
    if base in results:
        print(f"\nvs {base}, paired bootstrap over tiles "
              f"({BOOTSTRAP_TRIALS} draws, 95% CI):")
        for arm in results:
            if arm == base:
                continue
            ci = paired_bootstrap(arm, base, runs)
            dl = results[arm]["lift"] - results[base]["lift"]
            dr = results[arm]["ranking"] - results[base]["ranking"]
            lift_real = ci["lift_ci"][0] > 0 or ci["lift_ci"][1] < 0
            rank_real = ci["ranking_ci"][0] > 0 or ci["ranking_ci"][1] < 0
            print(f"  {arm}  lift {dl:+.2f} [{ci['lift_ci'][0]:+.2f},"
                  f"{ci['lift_ci'][1]:+.2f}] {'REAL' if lift_real else 'ns':<5} "
                  f"| ranking {dr:+.3f} [{ci['ranking_ci'][0]:+.3f},"
                  f"{ci['ranking_ci'][1]:+.3f}] {'REAL' if rank_real else 'ns'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
