"""GEPA-optimize the windowed candidate prompt against the editor's real cut.

`podmetrix.analyzer.highlights.build_window_prompt` is hand-written, and it
asks for "1-5 candidates" from every window whatever that window contains.
That is where the pool audit's 20-to-2 precision bottleneck starts: a stretch
the editor threw away still contributes bookmarks the editor has to reject.

This wires the same task into DSPy so the instruction can be *optimized*
against evidence instead of argued about. The score is the one this project
already believes (`weighted_coverage`): the share of the editor's own screen
time a window's candidates would have led them to, minus what watching those
candidates costs them. GEPA gets that number plus the missed moments in
words, and rewrites the instruction from the failures.

Ground truth is `truth-vod-a-weighted.json` — 24 marks carrying 505s of
a 16-minute edit, derived from the editor's own upload. One title, one
model. A win here is evidence that the method is *tunable*, not that the
tuned wording generalises; vod-b's truth set is DEGENERATE (harness.truth_health)
so there is no second title to confirm on yet.

The windows are cut smaller than production's 40k chars so one 3.7h VOD
yields enough examples to split train/val. Instructions transfer across
window size far better than few-shot demos do, which is why this optimizes
the instruction only.

Usage:
    llmw use Qwen/Qwen3.8-27B --tp 4 --pp 1 --max-model-len 16384 --max-num-seqs 8
    eval $(llmw env)
    python -m benchmark.gepa_window --auto light
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import dspy
from pydantic import BaseModel, Field

from benchmark.cache_key import video_id
from benchmark.metrics import overlap_seconds
from podmetrix.analyzer.highlights import _window_chunks
from podmetrix.analyzer.transcript import TRANSCRIPT_VERSION, TranscriptCue

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
VOD = HERE / "videos" / "vod-a.webm"
TRUTH = HERE / "truth-vod-a-weighted.json"

MIN_OVERLAP_S = 1.0  # `weighted_coverage`: any real overlap lands the editor
MIN_CANDIDATE_S, MAX_CANDIDATE_S = 30.0, 180.0  # the product's own promise
COST_WEIGHT = 0.6  # a window fully covered in bookmarks saves nobody a scrub


class Candidate(BaseModel):
    """One moment worth bookmarking, in whole seconds of the source video."""

    start: float = Field(description="start second, inside this window")
    end: float = Field(description="end second, inside this window")
    title: str = Field(description="snake_case name")
    reason: str = Field(description="why an editor would use it")


class FindWindowCandidates(dspy.Signature):
    """List the moments in this window of a gameplay transcript that could be a
    highlight of the whole video.

    Each candidate is 30-180 seconds, lies inside the window's own time span,
    and does not overlap another candidate."""

    video_name: str = dspy.InputField(desc="name of the recording")
    window_span: str = dspy.InputField(desc="'start-end' seconds this window covers")
    transcript: str = dspy.InputField(desc="timestamped lines, '[start-end] text'")
    candidates: list[Candidate] = dspy.OutputField(
        desc="moments worth clipping from this window"
    )


# ---------------------------------------------------------------- dataset


def cached_cues(video: Path, cache_dir: Path = CACHE) -> list[TranscriptCue]:
    """Whisper cues from the harness cache; never transcribes.

    This module runs in a venv without faster-whisper (dspy pulls enough as it
    is), so a cache miss is an error with a fix, not a silent 20-minute GPU
    job.
    """
    path = cache_dir / f"{video_id(str(video))}.v{TRANSCRIPT_VERSION}.cues.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no cached transcript for {video.name} at {path.name} — run "
            "`python -m benchmark.derive_truth_from_edit` first (needs the GPU venv)"
        )
    return [TranscriptCue(**c) for c in json.loads(path.read_text())]


def marks_in_span(marks: list[dict], start: float, end: float) -> list[dict]:
    """Truth marks the editor took from this window.

    A mark that straddles the boundary belongs to both windows: either window's
    candidates would have taken the editor to it.
    """
    return [m for m in marks if overlap_seconds(m["start"], m["end"], start, end) > 0]


def window_example(
    cues: list[TranscriptCue], marks: list[dict], name: str
) -> dspy.Example:
    """One transcript window as a DSPy example carrying its own truth."""
    start, end = cues[0].start, cues[-1].end
    lines = "\n".join(f"[{int(c.start)}-{int(c.end)}] {c.text}" for c in cues)
    return dspy.Example(
        video_name=name,
        window_span=f"{int(start)}-{int(end)}",
        transcript=lines,
        span=(start, end),
        marks=marks_in_span(marks, start, end),
    ).with_inputs("video_name", "window_span", "transcript")


def build_examples(
    cues: list[TranscriptCue], marks: list[dict], name: str, window_chars: int
) -> list[dspy.Example]:
    """Split the VOD into windows, each an example scored on its own marks."""
    return [
        window_example(window, marks, name)
        for window in _window_chunks(cues, window_chars)
    ]


def split_alternating(examples: list) -> tuple[list, list]:
    """Train/val by alternating windows, not by cutting the VOD in half.

    A first-half/second-half split trains on the setup and validates on the
    endgame — two different kinds of content, so the val number would measure
    the VOD's structure rather than the prompt.
    """
    return examples[::2], examples[1::2]


# ---------------------------------------------------------------- scoring


def valid_candidates(cands: list, start: float, end: float) -> tuple[list, list]:
    """Split candidates into (kept, rejected-with-reason).

    Same mechanical filter the product applies downstream, applied here so the
    score reflects what would survive to the editor and the feedback can name
    what was thrown away.
    """
    kept: list = []
    rejected: list[str] = []
    for c in cands:
        length = c.end - c.start
        if not (start <= c.start < c.end <= end):
            rejected.append(f"{c.title}: {int(c.start)}-{int(c.end)}s outside window")
        elif length < MIN_CANDIDATE_S or length > MAX_CANDIDATE_S:
            rejected.append(f"{c.title}: {int(length)}s long, must be 30-180s")
        elif any(overlap_seconds(c.start, c.end, k.start, k.end) > 0 for k in kept):
            rejected.append(f"{c.title}: overlaps an earlier candidate")
        else:
            kept.append(c)
    return kept, rejected


def coverage(cands: list, marks: list[dict]) -> tuple[float, list[dict], list[dict]]:
    """(share of this window's editor screen time reached, hit marks, missed marks).

    A window the editor used nothing from is fully covered by definition — the
    only way to lose points there is by spending the editor's time.
    """
    total = sum(m["edit_seconds"] for m in marks)
    if not marks or total <= 0:
        return 1.0, [], []
    hit = [
        m
        for m in marks
        if any(
            overlap_seconds(c.start, c.end, m["start"], m["end"]) >= MIN_OVERLAP_S
            for c in cands
        )
    ]
    missed = [m for m in marks if m not in hit]
    return sum(m["edit_seconds"] for m in hit) / total, hit, missed


def review_cost(cands: list, span: tuple[float, float]) -> float:
    """Fraction of the window the editor would have to watch as bookmarks."""
    length = max(span[1] - span[0], 1.0)
    return min(sum(c.end - c.start for c in cands) / length, 1.0)


def window_score(cov: float, cost: float) -> float:
    """Coverage paid for at the editor's time. Clamped to [0, 1]."""
    return max(0.0, min(1.0, cov - COST_WEIGHT * cost))


def feedback_text(
    example: dspy.Example,
    kept: list,
    rejected: list[str],
    cov: float,
    cost: float,
    hit: list[dict],
    missed: list[dict],
) -> str:
    """What GEPA reads instead of a bare number.

    The missed marks are quoted in the editor's own words: a reflection model
    can rewrite an instruction from "you skipped the part where she eats the
    alien fish", and cannot from "0.42".
    """
    start, end = example.span
    lines = [
        f"score {window_score(cov, cost):.2f} = coverage {cov:.2f} "
        f"- {COST_WEIGHT} x review budget {cost:.2f}",
        f"Window {int(start)}-{int(end)}s of the VOD. "
        f"You returned {len(kept)} usable candidates "
        f"({int(cost * 100)}% of the window's running time).",
    ]
    if rejected:
        lines.append("DROPPED before scoring (they never reach the editor):")
        lines += [f"  - {r}" for r in rejected]
    if not example.marks:
        lines.append(
            "The editor used NOTHING from this window in their final video. "
            "The best possible answer here is an empty candidate list; every "
            "candidate is pure cost."
        )
        return "\n".join(lines)
    lines.append(
        f"The editor's final video used {len(example.marks)} moments from this "
        f"window, worth {sum(m['edit_seconds'] for m in example.marks):.0f}s of "
        "their finished cut:"
    )
    for m in missed:
        lines.append(
            f"  MISSED {int(m['start'])}-{int(m['end'])}s "
            f"({m['edit_seconds']:.0f}s of the final cut): {m['note'][:110]}"
        )
    for m in hit:
        lines.append(
            f"  found  {int(m['start'])}-{int(m['end'])}s "
            f"({m['edit_seconds']:.0f}s of the final cut)"
        )
    if missed:
        lines.append(
            "A missed moment is the failure that matters: the editor goes back "
            "to scrubbing the raw VOD for it."
        )
    return "\n".join(lines)


def score_window(example: dspy.Example, pred, trace=None, pred_name=None, pred_trace=None):
    """GEPA metric: weighted coverage minus review cost, plus written feedback.

    Returns a `dspy.Prediction` carrying both, which is the whole reason for
    using GEPA over a score-only optimizer.
    """
    cands = list(getattr(pred, "candidates", None) or [])
    kept, rejected = valid_candidates(cands, *example.span)
    cov, hit, missed = coverage(kept, example.marks)
    cost = review_cost(kept, example.span)
    return dspy.Prediction(
        score=window_score(cov, cost),
        feedback=feedback_text(example, kept, rejected, cov, cost, hit, missed),
    )


def score_only(example: dspy.Example, pred, trace=None) -> float:
    """The same metric with the feedback dropped, for `dspy.Evaluate`."""
    return score_window(example, pred).score


# ---------------------------------------------------------------- run


def make_lm(model: str, base_url: str, api_key: str, **kw) -> dspy.LM:
    """An LM pointed at the local vLLM, with thinking off.

    A reasoning model narrates into `content` and blows the token budget
    before answering (bughunt, 2026-08-15), so the switch is off at the
    template level rather than hoped away in the prompt.
    """
    return dspy.LM(
        f"openai/{model}",
        api_base=base_url,
        api_key=api_key,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        **kw,
    )


def evaluate(program, devset: list, threads: int) -> float:
    """Mean window score over *devset*, as a plain float."""
    result = dspy.Evaluate(
        devset=devset,
        metric=score_only,
        num_threads=threads,
        display_progress=True,
        display_table=0,
    )(program)
    return float(getattr(result, "score", result))


def report(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vod", default=str(VOD))
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--window-chars", type=int, default=6000)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "x"))
    ap.add_argument("--auto", default="light", choices=["light", "medium", "heavy"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "gepa-window-vod-a.json"))
    args = ap.parse_args()

    if not args.base_url:
        ap.error("no --base-url and no OPENAI_BASE_URL (run `eval $(llmw env)`)")

    truth = json.loads(Path(args.truth).read_text())
    cues = cached_cues(Path(args.vod))
    examples = build_examples(
        cues, truth["marks"], Path(args.vod).stem, args.window_chars
    )
    train, val = split_alternating(examples)
    with_marks = sum(1 for e in examples if e.marks)
    print(
        f"{len(examples)} windows ({len(train)} train / {len(val)} val), "
        f"{with_marks} carry truth marks, {len(truth['marks'])} marks total"
    )

    dspy.configure(
        lm=make_lm(args.model, args.base_url, args.api_key,
                   temperature=0.0, max_tokens=2048)
    )
    program = dspy.Predict(FindWindowCandidates)

    print("\n== baseline (hand-written instruction)")
    base_train, base_val = evaluate(program, train, args.threads), evaluate(
        program, val, args.threads
    )
    print(f"baseline: train {base_train:.3f}  val {base_val:.3f}")

    print(f"\n== GEPA compile (auto={args.auto})")
    optimizer = dspy.GEPA(
        metric=score_window,
        auto=args.auto,
        reflection_lm=make_lm(
            args.model, args.base_url, args.api_key, temperature=1.0, max_tokens=4096
        ),
        num_threads=args.threads,
        track_stats=True,
    )
    optimized = optimizer.compile(program, trainset=train, valset=val)

    print("\n== optimized")
    opt_train, opt_val = evaluate(optimized, train, args.threads), evaluate(
        optimized, val, args.threads
    )
    print(f"optimized: train {opt_train:.3f}  val {opt_val:.3f}")

    out = Path(args.out)
    optimized.save(str(out.parent / f"{out.stem}.program.json"))
    report(
        out,
        {
            "model": args.model,
            "window_chars": args.window_chars,
            "windows": len(examples),
            "windows_with_marks": with_marks,
            "baseline": {"train": base_train, "val": base_val},
            "optimized": {"train": opt_train, "val": opt_val},
            "instruction": optimized.signature.instructions,
        },
    )
    print("\n== optimized instruction\n" + optimized.signature.instructions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
