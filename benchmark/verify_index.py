"""Does the index tell the truth, and does it miss things?

The two failures that matter — a label claiming something that never happened,
and an event the index stayed silent about — are both invisible to every
metric this project built before. Coverage-vs-random scores a *ranking*. This
scores the index itself, against a human who watched the footage.

Three verdicts, not two. "The human didn't write it down" is not proof a claim
is false: marks are terse, and a claim about something on screen cannot be
checked against a transcript at all. Collapsing that uncertainty into "lie"
would manufacture a failure rate, so unverifiable is its own bucket and gets
reported next to the others rather than folded into either.

  SUPPORTED     the marks or transcript show this happened
  CONTRADICTED  they show something else — this is the failure that kills trust
  UNVERIFIABLE  nothing here confirms or denies it (usually a visual claim)

The judge is a model, so the judge is itself measured: `--audit N` writes a
sample of its rulings for a human to check, and no number from this module
should be quoted without that error rate beside it.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark.judges import LOCAL_KINDS
from benchmark.marks import Mark, MarkFile, Slice, load_marks
from podmetrix.analyzer.highlights import parse_highlights

MATCH_PAD_SECONDS = 45.0
EVENT_SPAN_SECONDS = 15.0
VERDICTS = ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE")


@dataclass(frozen=True)
class Claim:
    """One assertion the index makes about one stretch of video."""

    id: str
    start: float
    end: float
    text: str
    kind: str  # summary | label | event


def claims_from_index(rows: list[dict]) -> list[Claim]:
    """Flatten an index file into individually checkable assertions.

    Handles both output shapes on purpose: the summary-per-tile runs already on
    disk, and the span-plus-bullets shape. A summary sentence is one claim; a
    span is its label plus one claim per bullet, each carrying its own time
    when the model gave one.
    """
    claims: list[Claim] = []
    for i, row in enumerate(rows):
        start, end = float(row["start"]), float(row["end"])
        events = row.get("events") or []
        if events:
            if row.get("label"):
                claims.append(Claim(f"{i}L", start, end, str(row["label"]), "label"))
            claims.extend(
                _event_claim(f"{i}E{j}", e, start, end)
                for j, e in enumerate(events)
                if str(e.get("text", "")).strip()
            )
        elif row.get("what_happened"):
            claims.append(
                Claim(f"{i}S", start, end, str(row["what_happened"]), "summary")
            )
    return claims


def _event_claim(claim_id: str, event: dict, span_start: float, span_end: float) -> Claim:
    """A bullet inside a span, anchored at its own time when it has one.

    A model that gives no timestamp for a bullet is saying "somewhere in this
    span", so the claim inherits the whole span rather than being pinned to its
    start — pinning would invent precision the model never claimed.
    """
    at = event.get("at")
    if at is None:
        return Claim(claim_id, span_start, span_end, str(event["text"]), "event")
    at = float(at)
    return Claim(claim_id, at, min(at + EVENT_SPAN_SECONDS, span_end), str(event["text"]), "event")


def claims_near(claims: list[Claim], start: float, end: float,
                pad: float = MATCH_PAD_SECONDS) -> list[Claim]:
    """Claims whose span comes within *pad* of a window.

    The pad exists because a 90-second span is a coarse container: an event at
    22:14 can legitimately be described by a claim anchored at 21:30, and
    demanding strict overlap would score a correct index as a miss.
    """
    return [c for c in claims if c.end > start - pad and c.start < end + pad]


def in_slices(items, slices: tuple[Slice, ...]):
    """Only judge material inside a stretch a human actually watched."""
    return [
        it for it in items
        if any(s.end > it.start and s.start < it.end for s in slices)
    ]


def recall_prompt(mark: Mark, candidates: list[Claim]) -> str:
    """Ask whether any nearby index entry describes the human's event."""
    listing = "\n".join(
        f"  [{c.id}] {int(c.start // 60)}:{int(c.start % 60):02d} {c.text}"
        for c in candidates
    ) or "  (the index says nothing in this stretch)"
    return f"""A human watched a video and wrote down one event:

  at {int(mark.start // 60)}:{int(mark.start % 60):02d} — "{mark.note}"

Here is everything an automatic index says about that part of the video:

{listing}

Does any of those entries describe the SAME event the human wrote down? \
Wording will differ — "caught a fish" and "she spears a fish while chatting" \
are the same event. A vaguer entry still counts if it clearly covers the \
event; an entry about something else does not, even if it is nearby in time.

Reply with ONLY this JSON:
{{"match": "the id, or null if nothing describes it", \
"why": "one short sentence"}}"""


def claim_prompt(claim: Claim, marks: list[Mark], transcript: str) -> str:
    """Ask whether one index claim is supported by what really happened."""
    written = "\n".join(
        f"  {int(m.start // 60)}:{int(m.start % 60):02d} — {m.note}" for m in marks
    ) or "  (nothing — this stretch has not been marked by a human yet, so the\n" \
         "   notes below are silent about it rather than denying anything)"
    return f"""An automatic index claims this about a stretch of video:

  "{claim.text}"

A human watched the same stretch and wrote down:

{written}

What was said out loud during it:

{transcript or "(no speech)"}

Decide whether the claim is true. Silence is not denial: the human's notes are \
brief and skip detail, and you cannot see the video at all, so anything that \
merely fails to appear is UNVERIFIABLE, never CONTRADICTED. Reserve \
CONTRADICTED for a claim the evidence actively works against — the speech says \
something different, or says the opposite happened.

Two things that are NOT contradictions, and are the most common way this \
judgement goes wrong:

* DIFFERENT WORDS FOR THE SAME THING. The claim and the notes were written by \
different observers who never agreed on vocabulary. "blue crystals" and \
"quartz", "habitat module" and "colony structure", "browses the Tools menu" \
and "building multitool" are the SAME event described twice. If the evidence \
you are about to quote describes the same happening in other words, that is \
SUPPORTED. It is never CONTRADICTED.
* SOMETHING ELSE HAPPENING NEARBY. The notes cover a whole stretch and the \
claim covers one moment inside it. A note about a different activity a few \
seconds away does not deny the claim; both can be true. Only a note or line \
about the SAME moment saying something incompatible is a contradiction.

Before you write CONTRADICTED, check your own evidence: if it would also serve \
as proof the claim is true, the verdict is SUPPORTED.

In particular, deaths, on-screen creatures, menus and anything else you would \
have to watch to confirm are UNVERIFIABLE unless the speech settles it.

  SUPPORTED     the notes or the speech show this happened
  CONTRADICTED  the notes or speech show something different — not merely absent
  UNVERIFIABLE  nothing here confirms or denies it

Reply with ONLY this JSON, and write the evidence BEFORE the verdict — a \
verdict written first tends to stand even when the evidence gathered after it \
points the other way:
{{"why": "one short sentence quoting your evidence", \
"verdict": "SUPPORTED or CONTRADICTED or UNVERIFIABLE"}}"""


def ask(judge, prompt: str, default: dict) -> dict:
    """Run the judge, returning *default* when it answers unusably.

    A judge failure is not a finding about the index, so it is recorded as its
    own outcome instead of being counted as a miss or a lie.
    """
    try:
        return parse_highlights(judge(prompt))
    except (ValueError, RuntimeError) as exc:
        return {**default, "judge_error": type(exc).__name__}


def check_recall(judge, marks: list[Mark], claims: list[Claim]) -> list[dict]:
    """One ruling per human mark: found in the index, or missed."""
    rulings = []
    for mark in marks:
        candidates = claims_near(claims, mark.start, mark.end)
        answer = ask(judge, recall_prompt(mark, candidates), {"match": None})
        matched = answer.get("match")
        rulings.append({
            "kind": "recall",
            "mark": asdict(mark),
            "candidates": [c.id for c in candidates],
            "match": matched if matched in {c.id for c in candidates} else None,
            "why": answer.get("why", ""),
            "judge_error": answer.get("judge_error"),
        })
    return rulings


def check_claims(judge, claims: list[Claim], marks: list[Mark],
                 transcript_for) -> list[dict]:
    """One ruling per index claim: supported, contradicted, or unverifiable."""
    rulings = []
    for claim in claims:
        nearby = [
            m for m in marks
            if m.end > claim.start - MATCH_PAD_SECONDS
            and m.start < claim.end + MATCH_PAD_SECONDS
        ]
        # The transcript window is padded well past the claim. A bullet
        # timestamped at the moment something starts is routinely describing a
        # sentence that finishes after it, and judging it against its own few
        # seconds convicts the index of things the speaker said one clause
        # later — a starved judge looks exactly like an accurate one.
        answer = ask(
            judge,
            claim_prompt(claim, nearby, transcript_for(
                claim.start - MATCH_PAD_SECONDS, claim.end + MATCH_PAD_SECONDS)),
            {"verdict": "UNVERIFIABLE"},
        )
        verdict = answer.get("verdict")
        rulings.append({
            "kind": "claim",
            "claim": asdict(claim),
            "verdict": verdict if verdict in VERDICTS else "UNVERIFIABLE",
            "why": answer.get("why", ""),
            "judge_error": answer.get("judge_error"),
        })
    return rulings


def summarise(rulings: list[dict]) -> dict:
    """Counts a human can argue with, plus the judge's own failure count."""
    recall = [r for r in rulings if r["kind"] == "recall"]
    claims = [r for r in rulings if r["kind"] == "claim"]
    found = sum(1 for r in recall if r["match"])
    counts = {v: sum(1 for r in claims if r["verdict"] == v) for v in VERDICTS}
    return {
        "marks": len(recall),
        "found": found,
        "missed": len(recall) - found,
        "recall": found / len(recall) if recall else 0.0,
        "claims": len(claims),
        **{v.lower(): counts[v] for v in VERDICTS},
        "contradicted_rate": counts["CONTRADICTED"] / len(claims) if claims else 0.0,
        "judge_errors": sum(1 for r in rulings if r.get("judge_error")),
    }


def verify(marked: MarkFile, rows: list[dict], judge, transcript_for) -> dict:
    """Score one index against one marks file, inside the marked slices only."""
    claims = in_slices(claims_from_index(rows), marked.slices)
    marks = [m for m in marked.marks if any(s.contains(m) for s in marked.slices)]
    rulings = check_recall(judge, marks, claims) + check_claims(
        judge, claims, marks, transcript_for
    )
    return {"summary": summarise(rulings), "rulings": rulings}


def audit_sheet(rulings: list[dict], sample: int, seed: int = 0) -> str:
    """A form for checking the judge by hand — its rulings, blanks for yours.

    The judge shares a model family with the indexer, so it can wave through a
    hallucination it would have produced itself. This sheet is the only thing
    standing between that and a published number.
    """
    picks = random.Random(seed).sample(rulings, min(sample, len(rulings)))
    lines = ["# judge audit — write agree/disagree on each blank line", ""]
    for i, r in enumerate(picks, start=1):
        if r["kind"] == "recall":
            mark = r["mark"]
            lines += [
                f"## {i}. RECALL  {mark['start'] / 60:.1f}m — {mark['note']}",
                f"judge said: {'FOUND as ' + r['match'] if r['match'] else 'MISSED'}"
                f"  ({r['why']})",
            ]
        else:
            claim = r["claim"]
            lines += [
                f"## {i}. CLAIM  {claim['start'] / 60:.1f}m — {claim['text']}",
                f"judge said: {r['verdict']}  ({r['why']})",
            ]
        lines += ["you: ", ""]
    return "\n".join(lines)


def _transcript_reader(vod: str | None):
    """Cached transcript slices, or a stub when no VOD is given."""
    if not vod:
        return lambda start, end: ""
    from benchmark.run_benchmark import cues_for

    cues = cues_for(vod)
    return lambda start, end: " ".join(
        c.text for c in cues if c.end > start and c.start < end
    )[:1500]


def _judge(engine: str, base_url: str, model: str | None, api_key: str | None):
    from benchmark.judges import build_judge

    backend = build_judge(engine, model, base_url, api_key)
    return lambda prompt: backend.chat_text(prompt, max_tokens=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marks", required=True)
    ap.add_argument("--index", required=True, help="JSONL from full_flow or event_index")
    ap.add_argument("--vod", default=None, help="for transcript context")
    ap.add_argument("--out", default=None, help="rulings JSONL")
    ap.add_argument("--audit", type=int, default=30, help="rulings to sample for audit")
    ap.add_argument("--audit-out", default=None)
    ap.add_argument("--engine", choices=LOCAL_KINDS, default="local",
                    help="which served model judges; --model overrides its name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    marked = load_marks(args.marks)
    if marked.orphans():
        print(f"WARNING: {len(marked.orphans())} marks fall outside every declared "
              f"slice; recall is scored only inside slices")
    rows = [json.loads(l) for l in Path(args.index).read_text().splitlines() if l.strip()]

    result = verify(
        marked, rows, _judge(args.engine, args.base_url, args.model, args.api_key),
        _transcript_reader(args.vod),
    )
    s = result["summary"]
    print(f"{Path(args.index).name} | {marked.marked_seconds / 60:.0f} min marked | "
          f"{s['marks']} marks | {s['claims']} claims")
    print(f"  MISSED        {s['missed']:>3}/{s['marks']} "
          f"(recall {s['recall']:.1%})")
    print(f"  CONTRADICTED  {s['contradicted']:>3}/{s['claims']} "
          f"({s['contradicted_rate']:.1%})")
    print(f"  supported     {s['supported']:>3}   unverifiable {s['unverifiable']:>3}")
    if s["judge_errors"]:
        print(f"  judge failed on {s['judge_errors']} prompts")

    out = args.out or f"{Path(args.index).stem}-rulings.jsonl"
    Path(out).write_text("\n".join(json.dumps(r) for r in result["rulings"]))
    audit = args.audit_out or f"{Path(args.index).stem}-audit.md"
    Path(audit).write_text(audit_sheet(result["rulings"], args.audit))
    print(f"\nwrote {out} and {audit}")
    print("Fill the audit sheet before quoting any number above.")


if __name__ == "__main__":
    main()
