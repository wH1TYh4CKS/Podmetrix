"""P0a quality-benchmark metrics: precision, recall, relative lift.

The gate (architecture doc A1): precision >= 60% against human picks AND
>= 20% relative lift over a naive baseline prompt, same model, same videos.
Pure functions only — no network, no model.
"""

from __future__ import annotations


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the intersection of two [start, end) intervals."""
    if a_end <= b_start or b_end <= a_start:
        return 0.0
    return min(a_end, b_end) - max(a_start, b_start)


MIN_PICK_SECONDS = 30.0
MAX_PICK_SECONDS = 180.0
MAX_PICKS_PER_VIDEO = 6


def pick_coverage(ov: float, pick_len: float, mark_len: float) -> float:
    """How much of the PICK the shared moment covers (product-gate rule).

    Asymmetric on purpose for the gate: a pick that is mostly filler is a
    bad clip even when it contains the moment. It is the wrong rule for a
    candidate-generation audit — see `mark_coverage` / `iou`.
    """
    return ov / pick_len if pick_len else 0.0


def mark_coverage(ov: float, pick_len: float, mark_len: float) -> float:
    """How much of the HUMAN MARK the shared moment covers."""
    return ov / mark_len if mark_len else 0.0


def either_coverage(ov: float, pick_len: float, mark_len: float) -> float:
    """Best of the two one-sided coverages — "same moment, any framing".

    Answers the audit question "did the engine surface this moment at all?"
    without punishing a pick for being longer or shorter than the derived
    mark, whose boundaries are themselves a clustering artifact.
    """
    return max(
        pick_coverage(ov, pick_len, mark_len),
        mark_coverage(ov, pick_len, mark_len),
    )


def iou(ov: float, pick_len: float, mark_len: float) -> float:
    """Intersection over union — symmetric, punishes both kinds of drift."""
    union = pick_len + mark_len - ov
    return ov / union if union else 0.0


MATCH_RULES = {
    "pick": pick_coverage,
    "mark": mark_coverage,
    "either": either_coverage,
    "iou": iou,
}


def valid_picks(picks: list[dict], duration: float) -> list[dict]:
    """Keep only picks that obey the rules BOTH prompts were given.

    Both the engine and the naive baseline are told "3-6 highlights, each
    30-180s, start<end<=duration". The engine's windowed path already drops
    its own violations before returning, so scoring the baseline's raw output
    against the engine's cleaned output would credit the engine with a filter
    the baseline never got — a precision gap with no method behind it
    (review B2). Applying the same mechanical rule to both sides makes the
    comparison prompt-vs-prompt again. Candidate-support validation stays
    engine-only: that one IS the architecture under test.
    """
    kept = []
    for p in picks:
        try:
            start, end = float(p["start"]), float(p["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= start < end <= duration):
            continue
        if not (MIN_PICK_SECONDS <= end - start <= MAX_PICK_SECONDS):
            continue
        kept.append(p)
    return kept[:MAX_PICKS_PER_VIDEO]


def pick_matches(
    picks: list[dict],
    human: list[dict],
    overlap_ratio: float = 0.5,
    rule: str = "pick",
    min_pick_seconds: float = MIN_PICK_SECONDS,
) -> tuple[int, list[bool]]:
    """Match each AI *picks* against the nearest human *human* mark.

    A pick counts as a hit when its *rule* coverage against some human mark
    reaches *overlap_ratio*. Each human mark can satisfy at most one pick;
    matching is greedy on overlap length.

    Defaults are the product gate: ``rule="pick"`` (overlap must cover half
    the pick) and a ``min_pick_seconds`` floor, because the prompt promises
    30-180s clips and an under-floor pick is a quality failure, not a hit
    (this stops the model gaming precision with instant clips).

    Both defaults are wrong for a *candidate-generation audit*: they score a
    pick that fully contains a short mark as a miss, and reject sub-floor
    candidates outright — which makes any "finer granularity" experiment
    unmeasurable. Audits should pass ``rule="either"`` (or ``"iou"``) and
    ``min_pick_seconds=0``.
    """
    score = MATCH_RULES[rule]
    matched = [False] * len(picks)
    used: set[int] = set()
    count = 0
    for i, p in enumerate(picks):
        best_len, best_j = 0.0, -1
        p_len = p["end"] - p["start"]
        if p_len < min_pick_seconds:
            continue
        for j, h in enumerate(human):
            if j in used:
                continue
            ov = overlap_seconds(p["start"], p["end"], h["start"], h["end"])
            if score(ov, p_len, h["end"] - h["start"]) >= overlap_ratio and ov > best_len:
                best_len, best_j = ov, j
        if best_j >= 0:
            matched[i] = True
            used.add(best_j)
            count += 1
    return count, matched


def precision(picks: list[dict], human: list[dict]) -> float:
    """Fraction of AI picks a human would accept, within ONE video.

    Timestamps are per-video seconds, so never pass concatenated lists from
    several videos — use `pooled_precision`.
    """
    if not picks:
        return 0.0
    count, _ = pick_matches(picks, human)
    return count / len(picks)


def recall(picks: list[dict], human: list[dict]) -> float:
    """Fraction of human picks the AI found."""
    if not human:
        return 0.0
    count, _ = pick_matches(picks, human)
    return count / len(human)


def f1(picks: list[dict], human: list[dict]) -> float:
    """Harmonic mean of precision and recall."""
    p, r = precision(picks, human), recall(picks, human)
    if p + r == 0.0:
        return 0.0
    return 2 * p * r / (p + r)


def pooled_precision(pairs: list[tuple[list[dict], list[dict]]]) -> float:
    """Precision over several videos: matches counted per video, then summed.

    Concatenating the videos first would let a pick from one video match a
    human mark from another (both are plain seconds), inflating the gate.
    """
    matched = total = 0
    for picks, human in pairs:
        count, _ = pick_matches(picks, human)
        matched += count
        total += len(picks)
    return matched / total if total else 0.0


def pooled_recall(pairs: list[tuple[list[dict], list[dict]]]) -> float:
    """Recall over several videos, matched per video then summed."""
    matched = total = 0
    for picks, human in pairs:
        count, _ = pick_matches(picks, human)
        matched += count
        total += len(human)
    return matched / total if total else 0.0


def relative_lift(cur: float, base: float) -> float:
    """Relative improvement of the engineered prompt over the naive one."""
    if base == 0.0:
        return float("inf") if cur > 0.0 else 0.0
    return (cur - base) / base


def gate_verdict(
    cur_precision: float,
    base_precision: float,
    cur_recall: float,
    precision_threshold: float = 0.60,
    lift_threshold: float = 0.20,
) -> dict:
    """Apply the P0a gate: precision >= threshold AND relative lift >= lift.

    A zero baseline precision makes any lift measure undefined — that is a
    degraded baseline (the naive prompt produced no usable picks), which
    must FAIL the lift check, not pass it by infinity. The lift field
    serializes as ``None`` for JSON safety on a zero baseline.
    """
    checks: dict = {
        "precision_threshold": precision_threshold,
        "precision": round(cur_precision, 3),
        "lift_threshold": lift_threshold,
        "recall": round(cur_recall, 3),
    }
    failures = []
    if cur_precision < precision_threshold:
        failures.append(
            f"precision {cur_precision:.3f} < {precision_threshold:.2f}"
        )
    if base_precision == 0.0:
        checks["lift"] = None
        checks["baseline_degraded"] = True
        failures.append(
            "baseline degraded (precision 0) — harness failure, not a measured lift"
        )
    else:
        lift = relative_lift(cur_precision, base_precision)
        checks["lift"] = round(lift, 3)
        if lift < lift_threshold:
            failures.append(f"lift {lift:.3f} < {lift_threshold:.2f}")
    return {"pass": not failures, "checks": checks, "failures": failures}


MIN_VIDEOS_SCORED = 5


def apply_harness_guard(
    verdict: dict,
    videos_scored: int,
    videos_failed: int,
    min_videos: int = MIN_VIDEOS_SCORED,
) -> dict:
    """Fail the gate when the numbers came from an incomplete run.

    A verdict computed over the videos that happened to survive is not the
    protocol's gate (A1 wants 5-8 videos, one >= 2h). The exit code already
    signals harness trouble, but `result.json` is what a human reads later —
    it must not say `gate: true` over three of six videos (review). Returns a
    new verdict; does not mutate *verdict*.
    """
    failures = list(verdict["failures"])
    if videos_failed:
        failures.append(
            f"{videos_failed} video(s) failed — gate not measured on the full set"
        )
    if videos_scored < min_videos:
        failures.append(
            f"only {videos_scored} video(s) scored — protocol requires {min_videos}-8"
        )
    return {
        "pass": not failures,
        "checks": dict(verdict["checks"]),
        "failures": failures,
    }