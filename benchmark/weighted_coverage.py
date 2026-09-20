"""Score against the editor's SCREEN TIME, not their segment count.

An editor's 16-minute video is not 21 equal moments. Some source moments got
90 seconds of the final cut — those are the hero beats the editor built the
video around. Others got 2 seconds of connective tissue. Segment-count recall
scores a tool that catches every hero beat and skips the tissue identically
to one that caught nothing, which is not what "did this save me the scrub"
means.

This re-derives the truth marks from the same cached whisper transcripts as
`derive_truth_from_edit`, but keeps what that script throws away: how many
seconds of the FINAL EDIT each source moment earned. Coverage is then the
fraction of the editor's actual video that a candidate set would have led
them to.

No GPU, no model: the transcripts are cached, the artifacts are on disk.

Usage:
    python -m benchmark.weighted_coverage
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.derive_truth_from_edit import (
    MAX_MARK_S,
    MERGE_GAP,
    MIN_MARK_S,
    anchor_edit_to_vod,
    build_windows,
    load_or_transcribe,
    normalize,
    word_index,
)
from benchmark.metrics import overlap_seconds

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
VOD = HERE / "videos" / "vod-a.webm"
EDIT = HERE / "videos" / "vod-a_edit.webm"

SETS = [
    ("generic pool (20 cands)", HERE / "pool-vod-a-qwen27b.json", "pool"),
    ("generic final (6 picks)", HERE / "pool-vod-a-qwen27b.json", "final"),
    ("gaming picks (6)", HERE / "picks-vod-a-qwen27b-gaming.json", "highlights"),
    ("probe pool (43 cands)", HERE / "pool-vod-a-probe-12x15s.json", None),
]


def cached_cues(path: Path):
    """Whisper cues from the harness cache (never re-transcribes here)."""
    return load_or_transcribe(str(path), CACHE, "large-v3", "cuda", "float16")


def weighted_marks(vod_cues, edit_cues) -> list[dict]:
    """Truth marks carrying `edit_seconds` — their weight in the final video.

    Same clustering as the truth generator, but the merge keeps each mark's
    contributing edit cues so their durations can be summed. A mark's weight
    is how long the editor's audience actually spent on that moment.
    """
    index = word_index([normalize(c.text) for c in vod_cues])
    anchors = anchor_edit_to_vod(edit_cues, vod_cues, index)
    windows = build_windows(anchors, edit_cues, vod_cues)

    windows.sort(key=lambda w: w["start"])
    merged: list[dict] = []
    for w in windows:
        prev = merged[-1] if merged else None
        if (
            prev
            and w["start"] - prev["end"] <= MERGE_GAP
            and w["end"] - prev["start"] <= MAX_MARK_S
        ):
            prev["end"] = max(prev["end"], w["end"])
            prev["cues"].extend(w["cues"])
            continue
        merged.append(dict(w, cues=list(w["cues"])))

    marks = []
    for w in merged:
        end = min(w["end"], w["start"] + MAX_MARK_S)
        if end - w["start"] < MIN_MARK_S:
            continue
        edit_seconds = sum(
            edit_cues[ei].end - edit_cues[ei].start for ei in set(w["cues"])
        )
        marks.append(
            {
                "start": round(w["start"], 2),
                "end": round(end, 2),
                "edit_seconds": round(edit_seconds, 2),
                "edit_cues": len(set(w["cues"])),
                "note": " | ".join(
                    edit_cues[ei].text.strip() for ei in sorted(set(w["cues"]))[:2]
                )[:90],
            }
        )
    return marks


def covered_marks(candidates: list[dict], marks: list[dict], min_ov: float) -> list[int]:
    """Marks a candidate set would actually take the editor to.

    Any real overlap counts: the product's job is to land the editor near the
    moment so they stop scrubbing, not to frame the cut for them.
    """
    return [
        j
        for j, m in enumerate(marks)
        if any(
            overlap_seconds(c["start"], c["end"], m["start"], m["end"]) >= min_ov
            for c in candidates
        )
    ]


def report(
    vod_path: Path = VOD,
    edit_path: Path = EDIT,
    out_path: Path | None = None,
    score_artifacts: bool = True,
) -> None:
    vod = cached_cues(vod_path)
    edit = cached_cues(edit_path)
    marks = weighted_marks(vod, edit)
    total_edit = sum(m["edit_seconds"] for m in marks)
    edit_len = max(c.end for c in edit)

    print(f"{len(marks)} truth marks | editor screen time attributed: "
          f"{total_edit:.0f}s of {edit_len:.0f}s edit "
          f"({total_edit / edit_len:.0%} of the final video)\n")

    print("weight distribution (top 8 by edit seconds):")
    for m in sorted(marks, key=lambda x: -x["edit_seconds"])[:8]:
        print(f"   {m['edit_seconds']:>6.1f}s ({m['edit_seconds'] / total_edit:>5.1%})"
              f"  vod {m['start']:>7.0f}-{m['end']:<7.0f} {m['note'][:52]}")
    print()

    for label, path, key in SETS if score_artifacts else []:
        data = json.loads(path.read_text())
        cands = data if key is None else data[key]
        review = sum(c["end"] - c["start"] for c in cands)
        vod_len = max(c.end for c in vod)
        print(f"== {label} (n={len(cands)})")
        print(f"   review budget {review / 60:>5.1f} min of bookmarks "
              f"({review / vod_len:.1%} of a {vod_len / 3600:.1f}h VOD) — "
              f"the editor watches this instead of the whole thing")
        for min_ov, name in ((1.0, "any overlap"), (15.0, "15s+ overlap")):
            hit = covered_marks(cands, marks, min_ov)
            count_recall = len(hit) / len(marks)
            weight = sum(marks[j]["edit_seconds"] for j in hit)
            print(f"   {name:<13} marks {len(hit):>2}/{len(marks)} "
                  f"({count_recall:>5.1%})   "
                  f"editor screen time {weight:>6.1f}s / {total_edit:.0f}s "
                  f"= {weight / total_edit:>5.1%}")
        print()

    out = out_path or (HERE / "truth-vod-a-weighted.json")
    out.write_text(
        json.dumps({"total_edit_seconds": round(total_edit, 2), "marks": marks}, indent=1)
    )
    print(f"wrote {out.name}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", default=str(VOD))
    ap.add_argument("--edit", default=str(EDIT))
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--no-artifacts",
        action="store_true",
        help="skip the engine-artifact scoring (only vod-a has those)",
    )
    args = ap.parse_args()
    report(
        Path(args.vod),
        Path(args.edit),
        Path(args.out) if args.out else None,
        score_artifacts=not args.no_artifacts,
    )


if __name__ == "__main__":
    main()
