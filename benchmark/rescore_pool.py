"""Re-score existing candidate artifacts under different match rules.

No model, no GPU: reads the JSON that earlier runs already produced and asks
one question — how much of the measured recall gap is the engine, and how
much is the match rule the harness happened to use?

The product gate rule (`rule="pick"`, 30s floor) answers "is this a good
clip?". A candidate-generation audit needs "did the engine surface this
moment at all?", which is `rule="either"` with the floor off. Anything that
moves between those two columns was never an engine miss.

Usage:
    python -m benchmark.rescore_pool
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.metrics import MATCH_RULES, overlap_seconds, pick_matches

HERE = Path(__file__).resolve().parent
TRUTH = HERE / "truth-vod-a.json"

# (label, path, key) — key None means the file is a bare list of candidates.
SETS = [
    ("generic pool (20 cands)", HERE / "pool-vod-a-qwen27b.json", "pool"),
    ("generic final (6 picks)", HERE / "pool-vod-a-qwen27b.json", "final"),
    ("generic picks artifact", HERE / "picks-vod-a-qwen27b.json", "highlights"),
    ("gaming picks artifact", HERE / "picks-vod-a-qwen27b-gaming.json", "highlights"),
    ("probe pool 12x15s (43 cands)", HERE / "pool-vod-a-probe-12x15s.json", None),
]

# (label, rule, min_pick_seconds, overlap_ratio)
CONFIGS = [
    ("gate  pick/0.5/30s floor", "pick", 30.0, 0.5),
    ("audit either/0.5/no floor", "either", 0.0, 0.5),
    ("audit iou/0.3/no floor", "iou", 0.0, 0.3),
    ("audit either/0.25/no floor", "either", 0.0, 0.25),
]


def load_truth(path: Path) -> list[dict]:
    """Human marks for the single benchmark video."""
    data = json.loads(path.read_text())
    return data["videos"][0]["human_picks"]


def load_candidates(path: Path, key: str | None) -> list[dict]:
    """Candidate list out of an artifact, whichever shape it was written in."""
    data = json.loads(path.read_text())
    return data if key is None else data[key]


def score(candidates: list[dict], truth: list[dict], config: tuple) -> dict:
    """Hits / precision / recall for one candidate set under one config."""
    _, rule, floor, ratio = config
    hits, matched = pick_matches(
        candidates, truth, overlap_ratio=ratio, rule=rule, min_pick_seconds=floor
    )
    return {
        "hits": hits,
        "precision": hits / len(candidates) if candidates else 0.0,
        "recall": hits / len(truth) if truth else 0.0,
        "matched": matched,
    }


def touching_marks(candidates: list[dict], truth: list[dict], min_ov: float = 1.0) -> int:
    """Truth marks that ANY candidate overlaps at all — the ceiling for rule tuning.

    Above this, no change to the match rule can help; the moment was never
    surfaced and the miss is real.
    """
    hit = set()
    for c in candidates:
        for j, h in enumerate(truth):
            if overlap_seconds(c["start"], c["end"], h["start"], h["end"]) >= min_ov:
                hit.add(j)
    return len(hit)


def unreachable_marks(candidates: list[dict], truth: list[dict]) -> list[int]:
    """Indexes of truth marks no candidate touches — genuine generation misses."""
    return [
        j
        for j, h in enumerate(truth)
        if not any(
            overlap_seconds(c["start"], c["end"], h["start"], h["end"]) >= 1.0
            for c in candidates
        )
    ]


def report() -> None:
    truth = load_truth(TRUTH)
    print(f"truth marks: {len(truth)}   rules available: {sorted(MATCH_RULES)}\n")
    for label, path, key in SETS:
        cands = load_candidates(path, key)
        ceiling = touching_marks(cands, truth)
        print(f"== {label}  (n={len(cands)})")
        print(f"   any-overlap ceiling: {ceiling}/{len(truth)} marks touched "
              f"({ceiling / len(truth):.1%})")
        for config in CONFIGS:
            r = score(cands, truth, config)
            print(
                f"   {config[0]:<28} hits {r['hits']:>2}  "
                f"P {r['precision']:.2f}  R {r['recall']:.3f}"
            )
        print()

    print("== marks no candidate ever touched (union of generic pool + probe)")
    pool = load_candidates(HERE / "pool-vod-a-qwen27b.json", "pool")
    probe = load_candidates(HERE / "pool-vod-a-probe-12x15s.json", None)
    missed = set(unreachable_marks(pool, truth)) & set(unreachable_marks(probe, truth))
    for j in sorted(missed):
        h = truth[j]
        note = h["note"][:70].replace("\n", " ")
        print(f"   #{j:<2} {h['start']:>8.0f}-{h['end']:<8.0f} {note}")
    print(f"   {len(missed)}/{len(truth)} unreachable by either run")


if __name__ == "__main__":
    report()
