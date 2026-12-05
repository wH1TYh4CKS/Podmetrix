"""Taste probe: shown a moment in isolation, does the model call it a highlight?

The pool audit says 12 of 21 editor-kept moments were never generated as
candidates. That has two very different causes with two very different fixes:

  * the model never SAW them  — window/budget/granularity problem
  * the model saw them and judged them boring — taste problem

This probe removes the seeing part. Each truth mark's own transcript is shown
alone and judged on its own merits. If the model rejects moments the editor
kept, no amount of extra candidate headroom (or a per-cue "quote mode") will
recover them, because the judgment that rejects them is downstream of both.

Decoys make the result readable: a model that says yes to everything scores
100% on truth marks and proves nothing. Random non-truth segments with the
same length distribution are judged in the same blind pass, so the number
that matters is the SEPARATION between the two, not the truth yes-rate.

Usage:
    python -m benchmark.taste_probe --api-key "$(llmw token show)"
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from benchmark.judges import build_judge, judge_label
from benchmark.metrics import overlap_seconds
from benchmark.run_benchmark import cues_for
from podmetrix.analyzer.highlights import parse_highlights

HERE = Path(__file__).resolve().parent
TRUTH = HERE / "truth-vod-a.json"
POOL = HERE / "pool-vod-a-qwen27b.json"
PROBE_POOL = HERE / "pool-vod-a-probe-12x15s.json"
VOD = HERE / "videos" / "vod-a.webm"
OUT_STEM = HERE / "taste-probe-vod-a"

DECOY_SEED = 0
DECOY_MARGIN = 60.0  # keep decoys clear of truth marks


def load_truth() -> list[dict]:
    return json.loads(TRUTH.read_text())["videos"][0]["human_picks"]


def load_generated() -> list[dict]:
    """Every candidate either run produced — what the engine actually surfaced."""
    pool = json.loads(POOL.read_text())["pool"]
    probe = json.loads(PROBE_POOL.read_text())
    return pool + probe


def engine_status(mark: dict, generated: list[dict]) -> str:
    """Whether the engine ever surfaced a candidate touching this mark."""
    touched = any(
        overlap_seconds(mark["start"], mark["end"], c["start"], c["end"]) >= 1.0
        for c in generated
    )
    return "surfaced" if touched else "never_generated"


def segment_text(cues, start: float, end: float) -> str:
    """Transcript lines inside a window, in the engine's own line format."""
    return "\n".join(
        f"[{int(c.start)}-{int(c.end)}] {c.text}"
        for c in cues
        if c.end > start and c.start < end
    )


def build_decoys(truth: list[dict], duration: float, rng: random.Random) -> list[dict]:
    """Random segments clear of every truth mark, matching truth's lengths.

    Same count and same length distribution as the truth set, so a yes-rate
    difference cannot be an artifact of segment size.
    """
    lengths = [m["end"] - m["start"] for m in truth]
    decoys: list[dict] = []
    attempts = 0
    while len(decoys) < len(truth) and attempts < 10_000:
        attempts += 1
        length = rng.choice(lengths)
        start = rng.uniform(0.0, duration - length)
        end = start + length
        clash = any(
            overlap_seconds(start - DECOY_MARGIN, end + DECOY_MARGIN, m["start"], m["end"]) > 0
            for m in truth + decoys
        )
        if not clash:
            decoys.append({"start": start, "end": end})
    return decoys


def build_judge_prompt(text: str, seconds: float) -> str:
    """Judge ONE segment on its own merits, blind to where it came from.

    Deliberately mirrors the product's editor persona: the question under
    test is the engine's taste, not some other model's.
    """
    return f"""You are a YouTube editor reviewing ONE {int(seconds)}-second stretch \
of a gameplay stream transcript. It mixes streamer commentary and in-game dialogue.

Would you keep this stretch in a highlights video?

Reply with ONLY this JSON:
{{"keep": true or false, "score": 0-10, "reason": "one short sentence"}}

Score 0 = filler nobody would clip, 10 = must-keep moment.

TRANSCRIPT:
{text}"""


def judge(backend, item: dict, cues) -> dict:
    """One model verdict for one segment."""
    text = segment_text(cues, item["start"], item["end"])
    prompt = build_judge_prompt(text, item["end"] - item["start"])
    raw = backend.chat_text(prompt, max_tokens=300)
    try:
        data = parse_highlights(raw)
    except ValueError:
        return {"keep": None, "score": None, "reason": f"unparseable: {raw[:80]!r}"}
    return {
        "keep": bool(data.get("keep")),
        "score": data.get("score"),
        "reason": str(data.get("reason", ""))[:160],
        "chars": len(text),
    }


def summarize(rows: list[dict], label: str) -> dict:
    """Keep-rate and mean score over a group of verdicts."""
    scored = [r for r in rows if r["keep"] is not None]
    keeps = [r for r in scored if r["keep"]]
    scores = [float(r["score"]) for r in scored if isinstance(r["score"], (int, float))]
    return {
        "group": label,
        "n": len(rows),
        "judged": len(scored),
        "keep_rate": len(keeps) / len(scored) if scored else 0.0,
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["local", "gemini", "mistral"], default="local")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="defaults per judge")
    ap.add_argument("--api-key", default=None, help="local endpoint only; "
                    "the cloud key comes from GEMINI_API_KEY / MISTRAL_API_KEY")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    label = judge_label(args.judge, args.model)
    out_path = Path(args.output) if args.output else Path(f"{OUT_STEM}-{label}.json")

    truth = load_truth()
    generated = load_generated()
    cues = cues_for(str(VOD))
    duration = max(c.end for c in cues)
    decoys = build_decoys(truth, duration, random.Random(DECOY_SEED))

    backend = build_judge(args.judge, args.model, args.base_url, args.api_key)
    print(f"judge: {label}")

    items = [
        {**m, "kind": "truth", "idx": i, "status": engine_status(m, generated)}
        for i, m in enumerate(truth)
    ] + [{**d, "kind": "decoy", "idx": i, "status": "decoy"} for i, d in enumerate(decoys)]
    random.Random(DECOY_SEED).shuffle(items)  # blind order

    rows = []
    for n, item in enumerate(items, 1):
        verdict = judge(backend, item, cues)
        rows.append({**item, **verdict})
        print(f"[{n}/{len(items)}] {item['kind']:<5} #{item['idx']:<2} "
              f"{item['start']:>7.0f}s keep={verdict['keep']} "
              f"score={verdict['score']} {verdict['reason'][:60]}")

    truth_rows = [r for r in rows if r["kind"] == "truth"]
    groups = [
        summarize(truth_rows, "truth (all)"),
        summarize([r for r in truth_rows if r["status"] == "surfaced"], "truth surfaced"),
        summarize(
            [r for r in truth_rows if r["status"] == "never_generated"],
            "truth never_generated",
        ),
        summarize([r for r in rows if r["kind"] == "decoy"], "decoy"),
    ]

    print(f"\n== summary ({label})")
    for g in groups:
        print(f"   {g['group']:<24} n={g['n']:<3} keep {g['keep_rate']:.2f}  "
              f"mean score {g['mean_score']:.2f}")

    out_path.write_text(
        json.dumps({"judge": label, "groups": groups, "rows": rows}, indent=1)
    )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
