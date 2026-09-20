"""Micro variant of the taste probe: judge the editor's actual line, not its span.

`taste_probe` judges the derived 30-180s truth spans, which leaves one hole:
the editor kept ~3 seconds out of each span, so a span the model calls filler
might still contain a beat the model would love in isolation. If so, the
failure is dilution (a granularity fix helps) rather than taste (it cannot).

Two framings are asked, because "would you keep this in a highlights video?"
is an unfair question about a 3-second quip:

  * `highlight` — the product's current question, unchanged
  * `montage`   — the hyper-cut question the real editor was answering

Decoys are random transcript lines of comparable length, so both arms are
read as separation from noise, not as an absolute keep-rate.

Usage:
    python -m benchmark.taste_probe_micro --api-key "$(llmw token show)"
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from podmetrix.analyzer.highlights import parse_highlights
from benchmark.judges import build_judge, judge_label
from benchmark.metrics import overlap_seconds
from benchmark.run_benchmark import cues_for
from benchmark.taste_probe import DECOY_SEED, VOD, load_truth, summarize

HERE = Path(__file__).resolve().parent
OUT_STEM = HERE / "taste-probe-micro-vod-a"


def anchor_text(mark: dict) -> str:
    """The editor's own kept line(s), as recovered by the truth generator."""
    return mark["note"].replace(" | ", "\n")


def decoy_lines(cues, truth: list[dict], rng: random.Random, n: int) -> list[str]:
    """Random transcript lines from outside every truth mark."""
    outside = [
        c
        for c in cues
        if not any(
            overlap_seconds(c.start, c.end, m["start"], m["end"]) > 0 for m in truth
        )
        and c.text.strip()
    ]
    picked = rng.sample(outside, min(n, len(outside)))
    return [c.text.strip() for c in picked]


FRAMINGS = {
    "highlight": (
        "You are a YouTube editor building a highlights video from a gameplay "
        "stream. Below is a short line from the transcript.\n\n"
        "Would you keep this moment?"
    ),
    "montage": (
        "You are a YouTube editor building a FAST comedy montage from a gameplay "
        "stream — average cut length about 3 seconds, built from short funny "
        "reactions, deadpan one-liners and awkward beats rather than long "
        "events. Below is a short line from the transcript.\n\n"
        "Would you cut this line into the montage?"
    ),
}


def build_micro_prompt(text: str, framing: str) -> str:
    """One line, one framing, same JSON contract as the span probe."""
    return f"""{FRAMINGS[framing]}

Reply with ONLY this JSON:
{{"keep": true or false, "score": 0-10, "reason": "one short sentence"}}

Score 0 = filler nobody would cut, 10 = must-keep moment.

LINE:
{text}"""


def judge(backend, text: str, framing: str) -> dict:
    """One model verdict for one line under one framing."""
    raw = backend.chat_text(build_micro_prompt(text, framing), max_tokens=300)
    try:
        data = parse_highlights(raw)
    except ValueError:
        return {"keep": None, "score": None, "reason": f"unparseable: {raw[:80]!r}"}
    return {
        "keep": bool(data.get("keep")),
        "score": data.get("score"),
        "reason": str(data.get("reason", ""))[:160],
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
    cues = cues_for(str(VOD))
    rng = random.Random(DECOY_SEED)
    decoys = decoy_lines(cues, truth, rng, len(truth))

    backend = build_judge(args.judge, args.model, args.base_url, args.api_key)
    print(f"judge: {label}")

    items = [
        {"kind": "truth", "idx": i, "text": anchor_text(m)} for i, m in enumerate(truth)
    ] + [{"kind": "decoy", "idx": i, "text": t} for i, t in enumerate(decoys)]

    rows = []
    for framing in FRAMINGS:
        shuffled = list(items)
        random.Random(DECOY_SEED).shuffle(shuffled)
        for n, item in enumerate(shuffled, 1):
            verdict = judge(backend, item["text"], framing)
            rows.append({**item, "framing": framing, **verdict})
            print(f"[{framing}/{n}] {item['kind']:<5} #{item['idx']:<2} "
                  f"keep={verdict['keep']} score={verdict['score']} "
                  f"| {item['text'][:50]!r}")

    print(f"\n== summary ({label})")
    groups = []
    for framing in FRAMINGS:
        arm = [r for r in rows if r["framing"] == framing]
        for kind in ("truth", "decoy"):
            g = summarize([r for r in arm if r["kind"] == kind], f"{framing}/{kind}")
            groups.append(g)
            print(f"   {g['group']:<22} n={g['n']:<3} keep {g['keep_rate']:.2f}  "
                  f"mean score {g['mean_score']:.2f}")

    out_path.write_text(
        json.dumps({"judge": label, "groups": groups, "rows": rows}, indent=1)
    )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
