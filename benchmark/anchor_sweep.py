"""How much of the editor's video can we actually attribute to the VOD?

`weighted_coverage` reported percentages of 196s — the edit time our anchor
pass managed to place on the VOD timeline — out of a 988s edit. If that 196s
is an artifact of a strict match ratio rather than a real ceiling, every
coverage number is scored against the wrong denominator.

The sweep lowers `MIN_RATIO` and watches two things move in opposite
directions:

  * attributed edit seconds — should rise as the threshold drops
  * out-of-order anchor rate — the false-positive proxy. An editor mostly
    preserves source order, so anchors that jump backwards relative to their
    neighbours are usually a phrase matching the wrong place in a 3.7h
    transcript. A ratio that buys attribution by buying disorder is buying
    noise.

Pick the loosest ratio that has not started paying in disorder.

Usage:
    python -m benchmark.anchor_sweep
"""

from __future__ import annotations

from pathlib import Path

from benchmark.derive_truth_from_edit import (
    anchor_edit_to_vod,
    normalize,
    word_index,
)
from benchmark import derive_truth_from_edit as dt
from benchmark.weighted_coverage import CACHE, EDIT, VOD, cached_cues

RATIOS = [0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45]


def out_of_order_rate(anchors: list[tuple]) -> float:
    """Fraction of anchors whose VOD position regresses against edit order.

    Anchors arrive in edit order; a correct alignment is mostly increasing in
    VOD index. Backwards jumps are the cheapest available smell for a phrase
    that matched somewhere it does not belong.
    """
    by_edit = sorted(anchors, key=lambda a: a[0])
    if len(by_edit) < 2:
        return 0.0
    regressions = sum(
        1 for prev, cur in zip(by_edit, by_edit[1:]) if cur[1] < prev[1]
    )
    return regressions / (len(by_edit) - 1)


def attributed_seconds(anchors: list[tuple], edit_cues) -> float:
    """Edit time whose source moment we located."""
    return sum(
        edit_cues[ei].end - edit_cues[ei].start for ei in {a[0] for a in anchors}
    )


def main() -> None:
    vod = cached_cues(VOD)
    edit = cached_cues(EDIT)
    edit_len = max(c.end for c in edit)
    speech = sum(c.end - c.start for c in edit)
    index = word_index([normalize(c.text) for c in vod])

    print(f"edit: {edit_len:.0f}s wall, {speech:.0f}s of speech cues, "
          f"{len(edit)} cues | vod: {len(vod)} cues\n")
    print(f"{'ratio':<8}{'anchored':<12}{'attributed':<14}{'% of speech':<13}"
          f"{'out-of-order'}")

    original = dt.MIN_RATIO
    try:
        for ratio in RATIOS:
            dt.MIN_RATIO = ratio
            anchors = anchor_edit_to_vod(edit, vod, index)
            attributed = attributed_seconds(anchors, edit)
            print(
                f"{ratio:<8.2f}{len(anchors):>4}/{len(edit):<7}"
                f"{attributed:>8.0f}s     {attributed / speech:>8.1%}     "
                f"{out_of_order_rate(anchors):>8.1%}"
            )
    finally:
        dt.MIN_RATIO = original


if __name__ == "__main__":
    main()
