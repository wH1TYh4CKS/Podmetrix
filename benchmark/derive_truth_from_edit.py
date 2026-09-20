"""Derive benchmark ground truth from a human-EDITED YouTube video.

Translates a finished edit (the editor's pick of what matters) back into
timeline offsets of the source VOD, so the P0a gate can score against a
real editorial decision, not an ad-hoc human mark.

Pipeline (all on this box, no network):
    whisper (GPU) -> both transcripts
    -> per-sentence anchor edit->VOD via word-index + fuzzy ratio
    -> monotonic windows, merge, 30-180s clamp -> truth.json

The engine under test is told "3-6 highlights, 30-180s each", so truth
windows are clamped the same way (30-180s); tiny B-roll cuts shorter than
30s are unscorable hits for any picker and are dropped, not counted as
misses (a 5s truth window would make recall a measure of pick length, not
highlight skill).

Writes:
    benchmark/.cache/{vod_id}.v{cues}.cues.json  (whisper cached for run_benchmark)
    truth.json (schema identical to mark_truth.py output)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from podmetrix.analyzer.transcript import (
    TRANSCRIPT_VERSION,
    TranscriptCue,
    transcribe,
)

from benchmark.cache_key import video_id

# Anchoring thresholds (swept 2026-08-09, see `benchmark/anchor_sweep.py`).
#
# 0.8 was chosen because exact-verbatim matches verified at that level, but it
# only attributed 199s of the edit's 890s of speech — so coverage was being
# scored against a denominator four times too small, and moments the editor
# clearly used counted as "not in the truth set" at all.
#
# Dropping to 0.6 attributes 516s (58%). The out-of-order rate does NOT rise
# with the looser ratio (~22% at every threshold including 0.9) because this
# editor genuinely reorders cuts — disorder is editorial, not match noise.
# The failure mode that DOES matter is short generic cues ("Okay.", "What?")
# fuzzy-matching anywhere in a 3.7h transcript, so anchors now require a
# minimum word count. That single filter drops isolated anchors — ones whose
# edit-neighbours land nowhere near them in the VOD — from 33% to 20%, at a
# cost of ~6% of attributed time.
MIN_RATIO = 0.6
MIN_ANCHOR_WORDS = 4
MERGE_GAP = 90.0
MIN_MARK_S = 30.0
MAX_MARK_S = 180.0
PAD_CUES = 2


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower())


def word_index(normalized_texts):
    index: dict[str, list[int]] = defaultdict(list)
    for i, text in enumerate(normalized_texts):
        for w in set(text.split()):
            if len(w) > 2:
                index[w].append(i)
    return index


def anchor_edit_to_vod(edit_cues, vod_cues, index):
    """Greedy sentence matching. Each edit cue -> best VOD cue (ratio >= MIN_RATIO).
    Returns list[(edit_idx, vod_idx, ratio, edit_start, vod_start)]."""
    anchors = []
    for ei, ec in enumerate(edit_cues):
        ed_words = set(normalize(ec.text).split())
        # Short lines carry no positional information: "Okay." fuzzy-matches
        # hundreds of places in a 3.7h transcript, and every one of those is a
        # coin flip pretending to be evidence.
        if len(normalize(ec.text).split()) < MIN_ANCHOR_WORDS:
            continue
        if not ed_words:
            continue
        cands: dict[int, list[str]] = {}
        for w in ed_words:
            for vi in index.get(w, ()):
                cands.setdefault(vi, []).append(w)

        best_vi, best_r = -1, 0.0
        for vi, shared in cands.items():
            score = len(shared) / len(ed_words)  # cheap prefilter
            if score < 0.3:
                continue
            r = SequenceMatcher(
                None, normalize(edit_cues[ei].text), normalize(vod_cues[vi].text)
            ).ratio()
            if r > best_r:
                best_r, best_vi = r, vi
        if best_vi >= 0 and best_r >= MIN_RATIO:
            anchors.append((ei, best_vi, best_r, ec.start, vod_cues[best_vi].start))
    return anchors


EXCERPT_OFFSET_STDEV = 30.0


def pair_is_an_edit(anchors, edit_cues, vod_cues) -> tuple[bool, str]:
    """Reject raw+clip pairs that only look like raw+edit pairs.

    A real edit selects moments from across the source, so the offset between
    edit time and source time JUMPS at every cut. A straight excerpt has a
    constant offset — someone clipped a segment and uploaded it. Both produce
    confident anchors and a plausible truth file, but an excerpt contains no
    editorial decision to score against: coverage would only measure whether
    the analyser fired inside one contiguous block.

    Caught on a podcast pair (2026-08-09) whose offset held at 5.14 minutes
    for the entire 13-minute "edit" — six minutes of GPU transcription that
    could not answer the question it was run for.
    """
    offsets = sorted(
        vod_cues[vi].start - edit_cues[ei].start for ei, vi, *_ in anchors
    )
    if len(offsets) < 5:
        return False, f"only {len(offsets)} anchors — alignment failed"
    # Trim the tails: a handful of spurious fuzzy matches always land far away
    # and would hide a constant offset behind their own spread.
    core = offsets[len(offsets) // 10 : -len(offsets) // 10 or None]
    mean = sum(core) / len(core)
    stdev = (sum((o - mean) ** 2 for o in core) / len(core)) ** 0.5
    if stdev < EXCERPT_OFFSET_STDEV:
        return False, (
            f"offset is constant (stdev {stdev:.1f}s over {len(core)} anchors, "
            f"mean {mean / 60:.2f} min) — this is a contiguous EXCERPT, not an "
            "edit; there is no editorial selection to score"
        )
    return True, f"offset stdev {stdev / 60:.1f} min — cuts jump, looks like a real edit"


def build_windows(anchors, edit_cues, vod_cues):
    """Group anchored edit sentences into VOD moments.

    Anchors are clustered by VOD locality (cue-index gap <= 2: the editor's
    cut may compress or reorder, but the SOURCE moment stays a contiguous
    run of whisper cues). Each cluster's window spans its cues plus PAD_CUES
    of neighbours, so a 12s spoke segment becomes a window covering the
    moment's full breath.
    """
    anchors.sort(key=lambda a: a[1])  # by VOD cue index
    windows = []
    cur = None
    for ei, vi, r, es, vs in anchors:
        lo, hi = max(0, vi - PAD_CUES), min(len(vod_cues) - 1, vi + PAD_CUES)
        span = (vod_cues[lo].start, vod_cues[hi].end)
        if cur is None or vi - cur["last_vi"] > 2:
            if cur:
                cur["end"] = vod_cues[cur["last_vi"] + PAD_CUES].end
                windows.append(cur)
            cur = {"start": span[0], "end": span[1],
                   "last_vi": hi, "cues": [ei]}
        else:
            cur["end"] = max(cur["end"], span[1])
            cur["last_vi"] = hi
            cur["cues"].append(ei)
    if cur:
        hi = min(len(vod_cues) - 1, cur["last_vi"] + PAD_CUES)
        cur["end"] = max(cur["end"], vod_cues[hi].end)
        windows.append(cur)
    return windows


def merge_and_clamp(windows, edit_cues):
    windows.sort(key=lambda w: w["start"])
    merged = []
    for w in windows:
        if merged and w["start"] - merged[-1]["end"] <= MERGE_GAP \
                and w["end"] - merged[-1]["start"] <= MAX_MARK_S:
            merged[-1]["end"] = max(merged[-1]["end"], w["end"])
            continue
        merged.append(dict(w))
    marks = []
    for w in merged:
        if w["end"] - w["start"] < MIN_MARK_S:
            continue
        end = min(w["end"], w["start"] + MAX_MARK_S)
        if end - w["start"] < MIN_MARK_S:
            continue
        notes = " | ".join(
            edit_cues[ei].text.strip() for ei in sorted(w["cues"])[:3]
        )
        marks.append({"start": round(w["start"], 2), "end": round(end, 2),
                      "note": notes[:160]})
    return marks


def load_or_transcribe(path: str, cache_dir: Path, model: str, device: str,
                       compute_type: str) -> list:
    """Reuse the harness cache when present (a GPU transcription of a 3.7h
    VOD is minutes of GPU time — never redo it after a crash)."""
    cache = cache_dir / f"{video_id(path)}.v{TRANSCRIPT_VERSION}.cues.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [TranscriptCue(**c) for c in raw]
    cues = transcribe(path, model=model, device=device, compute_type=compute_type)
    if cues:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([c.model_dump() for c in cues]))
    return cues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vod", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--output", default="truth.json")
    ap.add_argument("--cache-dir", default="benchmark/.cache")
    args = ap.parse_args()

    vod_path, edit_path = args.vod, args.edit
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"transcribing VOD ({args.model} {args.device})...")
    vod = load_or_transcribe(vod_path, cache_dir, args.model, args.device,
                             args.compute_type)
    if not vod:
        print("VOD transcription failed/empty"); return 1
    print(f"  vod cues: {len(vod)}")

    print("transcribing edit...")
    edit = load_or_transcribe(edit_path, cache_dir, args.model, args.device,
                              args.compute_type)
    if not edit:
        print("edit transcription failed/empty"); return 1
    print(f"  edit cues: {len(edit)}")

    index = word_index([normalize(c.text) for c in vod])
    anchors = anchor_edit_to_vod(edit, vod, index)
    print(f"anchored {len(anchors)}/{len(edit)} edit cues "
          f"(ratio >= {MIN_RATIO})")
    if not anchors:
        print("no anchors — alignment failed")
        return 2

    is_edit, verdict = pair_is_an_edit(anchors, edit, vod)
    print(f"pair check: {verdict}")
    if not is_edit:
        print("REJECTED — this pair cannot produce scorable truth")
        return 3

    windows = build_windows(anchors, edit, vod)
    marks = merge_and_clamp(windows, edit)
    covered = sum(m["end"] - m["start"] for m in marks)

    truth = {"videos": [
        {"file": str(Path(vod_path).resolve()),
         "human_picks": marks,
         "note": "auto-derived from editor's video via whisper alignment"}
    ]}
    out = Path(args.output)
    out.write_text(json.dumps(truth, indent=2))
    print(f"windows: {len(windows)} -> marks: {len(marks)} "
          f"({covered:.0f}s truth time, avg {covered / max(len(marks), 1):.1f}s)")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())