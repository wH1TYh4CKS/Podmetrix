"""Does prompt wording move the tile-scoring number, or is it at its ceiling?

The pre-check for `EXPERIMENT-prompt-headroom-2026-08-16.md`. Before spending
an optimizer's budget rewriting a prompt, measure whether rewriting a prompt
can do anything here at all: score the same tiles, with the same frames, the
same model and the same sampling, under five different instructions, and
compare the spread between them against the run-to-run drift of one of them.

Small spread means the task is limited by what the model can see, not by how
it was asked, and no amount of instruction search will help. Large spread
means the search space is live.

The five arms are fixed in `ARMS`. Two of them are not inventions:

  * **P0** is the shipped v1 wording, imported from `full_flow` rather than
    copied, so it cannot drift away from what the product actually sends.
  * **P1** is the rubric variant, verbatim from commit d00fa19^ — the one that
    was measured at x1.77 against v1's x2.32 and reverted. It is here as a
    positive control: a harness that cannot reproduce P1 < P0 is not measuring
    the earlier effect, and none of its other numbers can be trusted.

Frames are extracted once and replayed from disk into every arm. Re-grabbing
them per arm would let ffmpeg seek jitter enter the experiment as if it were a
difference between prompts.

Usage:
    vlm start
    python -m benchmark.prompt_headroom run  --vod benchmark/videos/vod-a.webm
    python -m benchmark.prompt_headroom score --truth benchmark/truth-vod-a-weighted.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics as st
from pathlib import Path

from benchmark.cache_key import video_id
from benchmark.full_flow import (
    FRAMES_PER_TILE,
    TILE_SECONDS,
    grab_frames,
    tile_bounds,
    transcript_slice,
)
from benchmark.full_flow import (
    build_prompt as v1_prompt,
)
from benchmark.harness import probe_backend, run_manifest
from benchmark.judges import build_judge
from benchmark.run_benchmark import cues_for
from benchmark.score_flow import coverage, pick_within_budget, random_baseline
from podmetrix.analyzer.highlights import parse_highlights
from podmetrix.analyzer.profiles import get_profile

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
DEFAULT_VOD = HERE / "videos" / "vod-a.webm"
DEFAULT_TRUTH = HERE / "truth-vod-a-weighted.json"
OUT_DIR = HERE / "headroom"

BUDGET_MIN = 30.0
THRESHOLD = 7.0


# ------------------------------------------------------------------ the arms


def rubric_prompt(profile, text: str, start: float, end: float) -> str:
    """P1 — the reverted rubric variant, verbatim from commit d00fa19^.

    Anchored bands, a stated base rate and a forced evidence field. Measured
    at x1.77 (gameplay) against v1's x2.32. Reproduced here as the positive
    control; the wording is not to be improved.
    """
    categories = ", ".join(profile.bookmarks)
    return f"""You are helping a video editor review a long stream recording so \
they can skip straight to editing. Below is one {int(end - start)}-second \
stretch (from {int(start)}s to {int(end)}s): a few frames from it and its \
transcript.

{profile.brief()}

Rate this stretch. Use the full scale — in a typical multi-hour stream only \
about one stretch in five is worth an editor's time, and most of what you see \
will be ordinary:

  0-2  nothing happens; routine activity or dead air
  3-4  mildly diverting, but an editor would scroll past it
  5-6  something occurs, but it is not worth a clip on its own
  7-8  clearly worth bookmarking; a real moment with a payoff
  9-10 outstanding; the editor would build a segment around this

Point at the single strongest piece of evidence for your score. If you cannot \
name a specific thing that happens — a line, a reaction, an event on screen — \
the score is 4 or below.

Reply with ONLY this JSON:
{{"score": 0-10, "evidence": "the strongest specific thing in this stretch", \
"category": one of [{categories}], \
"what_happened": "one sentence describing the actual event"}}

TRANSCRIPT:
{text}"""


def outcome_prompt(profile, text: str, start: float, end: float) -> str:
    """P2 — score the editor's decision, not the stretch's interestingness.

    Every other arm asks some form of "is this good?". This one asks the
    question the truth set actually answers: did this survive to the published
    cut? If pointing the model at the downstream decision helps, that is the
    cheapest possible finding.
    """
    categories = ", ".join(profile.bookmarks)
    return f"""A streamer recorded {int(start)}s-{int(end)}s of a multi-hour \
session. Their editor later published a short video cut from the whole \
recording — only a small fraction of the footage survived.

{profile.brief()}

Below are a few frames from this {int(end - start)}-second stretch and its \
transcript. Judge one thing: how likely is it that a second of this stretch \
made it into that published video?

Score 0-10, where 10 means "certainly in the final cut" and 0 means "certainly \
left on the cutting-room floor". Most stretches did not make it.

Reply with ONLY this JSON:
{{"score": 0-10, "category": one of [{categories}], \
"what_happened": "one sentence describing the actual event"}}

TRANSCRIPT:
{text}"""


def negative_prompt(profile, text: str, start: float, end: float) -> str:
    """P3 — name the failure patterns to skip.

    The shape GEPA proposed unprompted at iteration 12 of the window run, where
    it scored 3.0/3.0 on its minibatch and 0.42 on the full valset. Worth one
    arm to see whether the pathology is the shape itself or the overfitting.
    """
    categories = ", ".join(profile.bookmarks)
    return f"""You are helping a video editor review a long stream recording. \
Below is one {int(end - start)}-second stretch (from {int(start)}s to \
{int(end)}s): a few frames and its transcript.

{profile.brief()}

Editors throw away far more than they keep. These are the traps — stretches \
that feel worth keeping while you watch them and get cut anyway:

  * Tension with no payoff: build-up, near-miss, or panic that resolves into
    nothing. The payoff is the clip, not the panic.
  * Routine progress: crafting, walking, inventory, menus — however chatty.
  * Casual chat and donation reads with no reaction attached to them.
  * Repetition: the fourth time the same joke or the same death happens, the
    first one is already in the video.

Score this stretch 0-10 for whether an editor keeps it, after discounting \
anything that matches a trap above.

Reply with ONLY this JSON:
{{"score": 0-10, "category": one of [{categories}], \
"what_happened": "one sentence describing the actual event"}}

TRANSCRIPT:
{text}"""


def minimal_prompt(profile, text: str, start: float, end: float) -> str:
    """P4 — the floor. How much of v1's number is wording, how much the model?"""
    categories = ", ".join(profile.bookmarks)
    return f"""Below are frames and the transcript from a \
{int(end - start)}-second stretch of a stream recording.

Score it 0-10 for how much a video editor would want it.

Reply with ONLY this JSON:
{{"score": 0-10, "category": one of [{categories}], \
"what_happened": "one sentence describing the actual event"}}

TRANSCRIPT:
{text}"""


ARMS = {
    "P0": ("v1 production (control)", v1_prompt),
    "P1": ("rubric variant (positive control, known x1.77)", rubric_prompt),
    "P2": ("outcome-framed", outcome_prompt),
    "P3": ("negative-constraint", negative_prompt),
    "P4": ("minimal", minimal_prompt),
    "P0b": ("v1 production, replicate (noise floor)", v1_prompt),
}


# ------------------------------------------------------------------ frames


def frame_dir(vod: Path) -> Path:
    return CACHE / f"frames-{video_id(str(vod))}"


def cache_frames(vod: Path, tiles: list[tuple[float, float]]) -> Path:
    """Extract every tile's frames once; later arms replay these exact bytes.

    Skips tiles already on disk, so an interrupted extraction resumes.
    """
    out = frame_dir(vod)
    out.mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(tiles):
        if (out / f"{i:04d}-0.jpg").exists():
            continue
        for k, blob in enumerate(grab_frames(str(vod), start, end)):
            (out / f"{i:04d}-{k}.jpg").write_bytes(blob)
        if i % 20 == 0:
            print(f"  frames {i}/{len(tiles)}")
    return out


def load_frames(dir_path: Path, index: int) -> list[bytes]:
    return [
        p.read_bytes()
        for p in sorted(dir_path.glob(f"{index:04d}-*.jpg"))
    ]


# ------------------------------------------------------------------ running


def score_tile(backend, prompt: str, frames: list[bytes]) -> dict:
    """One model verdict, schema-tolerant across the arms' differing fields.

    The arms ask for different extra keys (`bookmark`, `evidence`, neither);
    only `score` is compared, so a missing extra is not a failure. A reply that
    does not parse at all is recorded as one — that is DV4, not a bad score.
    """
    content = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(f).decode()}"}}
        for f in frames
    ]
    content.append({"type": "text", "text": prompt})
    raw = backend.chat_vision(content, max_tokens=300)
    try:
        data = parse_highlights(raw)
    except (ValueError, json.JSONDecodeError):
        return {"score": None, "category": None,
                "what_happened": f"unparseable: {raw[:80]!r}", "frames": len(frames)}
    score = data.get("score")
    return {
        "score": float(score) if isinstance(score, (int, float)) else None,
        "category": data.get("category"),
        "what_happened": str(data.get("what_happened", ""))[:200],
        "frames": len(frames),
    }


def done_indexes(path: Path) -> set[int]:
    if not path.exists():
        return set()
    seen = set()
    for line in path.read_text().splitlines():
        try:
            seen.add(json.loads(line)["index"])
        except (json.JSONDecodeError, KeyError):
            continue
    return seen


def run_arm(arm: str, backend, profile, cues, tiles, frames_dir: Path | None,
            out_path: Path) -> None:
    """Score every tile under one arm's prompt, resumable.

    *frames_dir* of ``None`` runs the task text-only. That is not a compromise
    made for want of video: `frame_density` measured zero frames against
    twelve on this same task and could not separate them, so a transcript-only
    arm scores like the shipped configuration while letting a truth set be
    built from a 270MB audio download instead of an 8GB one.
    """
    _, builder = ARMS[arm]
    already = done_indexes(out_path)
    print(f"\n== {arm}: {ARMS[arm][0]} ({len(already)} cached)")
    with out_path.open("a") as fh:
        for i, (start, end) in enumerate(tiles):
            if i in already:
                continue
            prompt = builder(profile, transcript_slice(cues, start, end), start, end)
            frames = [] if frames_dir is None else load_frames(frames_dir, i)
            verdict = score_tile(backend, prompt, frames)
            fh.write(json.dumps({"index": i, "start": start, "end": end, **verdict}) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"   [{i:>3}/{len(tiles)}] score={verdict['score']}")


# ------------------------------------------------------------------ scoring


def spearman(xs: list[float], ys: list[float]) -> float:
    """Rank correlation, ties averaged. No scipy in this venv, and one
    correlation does not justify the dependency."""
    def ranks(vs):
        order = sorted(range(len(vs)), key=lambda i: vs[i])
        out = [0.0] * len(vs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vs[order[j + 1]] == vs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def tile_edit_seconds(row: dict, marks: list[dict]) -> float:
    """Editor screen time attributable to the marks this tile touches.

    The regression target for DV2: a tile is worth what the editor took from
    the moments it overlaps.
    """
    from benchmark.metrics import overlap_seconds

    return sum(
        m["edit_seconds"]
        for m in marks
        if overlap_seconds(row["start"], row["end"], m["start"], m["end"]) > 0
    )


def arm_metrics(rows: list[dict], marks: list[dict], total_edit: float,
                duration: float) -> dict:
    """DV1-DV4 for one arm."""
    scored = [r for r in rows if r.get("score") is not None]
    failure_rate = 1 - len(scored) / len(rows) if rows else 1.0

    chosen = pick_within_budget(rows, BUDGET_MIN * 60, THRESHOLD)
    spans = [(r["start"], r["end"]) for r in chosen]
    n_hit, cov = coverage(spans, marks, total_edit) if spans else (0, 0.0)
    mean_rand, _ = (
        random_baseline([e - s for s, e in spans], duration, marks, total_edit)
        if spans else (0.0, 0.0)
    )

    values = [r["score"] for r in scored]
    return {
        "lift": cov / mean_rand if mean_rand else 0.0,          # DV1
        "coverage": cov,
        "moments": n_hit,
        "bookmarks": len(chosen),
        "minutes": sum(e - s for s, e in spans) / 60,
        "spearman": spearman(                                     # DV2
            values, [tile_edit_seconds(r, marks) for r in scored]
        ),
        "score_mean": st.mean(values) if values else 0.0,        # DV3
        "score_sd": st.pstdev(values) if len(values) > 1 else 0.0,
        "score_distinct": len(set(values)),
        "failure_rate": failure_rate,                             # DV4
        "n": len(rows),
    }


def bootstrap_lift_sd(rows: list[dict], marks: list[dict], total_edit: float,
                      duration: float, trials: int = 200, seed: int = 0) -> float:
    """Sampling SD of DV1, by resampling tiles with replacement.

    The backend probed deterministic, so replaying one arm twice produces the
    same bytes and a run-drift noise floor of exactly zero — which would make
    "spread >= 2 x noise" true for any spread at all. The real uncertainty is
    not the sampler, it is that this is 148 tiles and 24 marks from one video:
    resample the tile population and see how far the headline moves.

    Recorded as an amendment to the protocol, made after the capability probe
    and before any arm was scored.
    """
    import random as _random

    rng = _random.Random(seed)
    lifts = []
    for _ in range(trials):
        draw = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        lifts.append(arm_metrics(draw, marks, total_edit, duration)["lift"])
    return st.pstdev(lifts) if len(lifts) > 1 else 0.0


def report(truth_path: Path, out_dir: Path) -> dict:
    truth = json.loads(truth_path.read_text())
    marks, total_edit = truth["marks"], truth["total_edit_seconds"]

    results = {}
    for arm in ARMS:
        path = out_dir / f"{arm}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        duration = max(r["end"] for r in rows)
        results[arm] = arm_metrics(rows, marks, total_edit, duration)
        if arm == "P0":
            results[arm]["bootstrap_sd"] = bootstrap_lift_sd(
                rows, marks, total_edit, duration
            )

    print(f"\n{'arm':<5} {'':<44} {'DV1 lift':>9} {'DV2 rho':>8} "
          f"{'DV3 mean':>9} {'sd':>5} {'uniq':>5} {'DV4 fail':>9}")
    for arm, m in results.items():
        print(f"{arm:<5} {ARMS[arm][0]:<44} {m['lift']:>8.2f}x {m['spearman']:>8.3f} "
              f"{m['score_mean']:>9.2f} {m['score_sd']:>5.2f} "
              f"{m['score_distinct']:>5} {m['failure_rate']:>8.1%}")

    verdict = decide(results)
    print("\n" + verdict["text"])
    return {"arms": results, "verdict": verdict}


def decide(results: dict) -> dict:
    """Apply the pre-registered decision rule. No adjustment after the fact."""
    main_arms = [a for a in results if a != "P0b"]
    if not main_arms:
        return {"text": "no arms scored", "headroom": None}

    lifts = {a: results[a]["lift"] for a in main_arms}
    spread = max(lifts.values()) - min(lifts.values())
    noise = (
        abs(results["P0"]["lift"] - results["P0b"]["lift"])
        if "P0" in results and "P0b" in results
        else None
    )

    lines = [
        f"spread across arms : {spread:.2f}x  "
        f"(best {max(lifts, key=lambda a: lifts[a])} {max(lifts.values()):.2f}x, "
        f"worst {min(lifts, key=lambda a: lifts[a])} {min(lifts.values()):.2f}x)"
    ]
    if noise is None:
        lines.append("noise floor        : not measured (P0b missing)")
        return {"text": "\n".join(lines), "headroom": None, "spread": spread}

    boot = results.get("P0", {}).get("bootstrap_sd", 0.0)
    effective = max(noise, boot)
    lines.append(f"run drift (P0/P0b)  : {noise:.2f}x")
    lines.append(f"bootstrap SD of DV1 : {boot:.2f}x  (148 tiles, 24 marks, resampled)")
    lines.append(f"noise floor used    : {effective:.2f}x  (the larger of the two)")

    control_ok = results.get("P1", {}).get("lift", 9) < results.get("P0", {}).get("lift", 0)
    lines.append(
        f"positive control    : P1 {'BELOW' if control_ok else 'NOT below'} P0 — "
        + ("reproduces the earlier result" if control_ok
           else "DOES NOT reproduce; treat every number here as suspect")
    )
    headroom = spread >= 2 * effective
    lines.append(
        f"\nVERDICT: {'HEADROOM EXISTS' if headroom else 'NO HEADROOM'} "
        f"(spread {spread:.2f} vs 2x noise {2 * effective:.2f}) — "
        + ("proceed to GEPA under a three-way split"
           if headroom else "prompt search is not the lever on this task")
    )
    return {"text": "\n".join(lines), "headroom": headroom, "spread": spread,
            "run_drift": noise, "bootstrap_sd": boot, "noise": effective,
            "control_ok": control_ok}


# ------------------------------------------------------------------ cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["run", "score", "frames"])
    ap.add_argument("--vod", default=str(DEFAULT_VOD))
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH))
    ap.add_argument("--profile", default="gaming")
    ap.add_argument("--engine", default="local")
    # Env-first: an unauthenticated probe fails as `json: BackendError` and
    # reads exactly like a model with no vision tower (one run already died
    # that way in `frame_density`).
    ap.add_argument("--base-url",
                    default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8081/v1"))
    ap.add_argument("--model", default=os.environ.get("PODMETRIX_MODEL", "qwen3-vl-30b"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "vlm"))
    ap.add_argument("--tile", type=float, default=TILE_SECONDS)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--no-frames", action="store_true",
                    help="transcript only — required for audio-only sources, and "
                         "measured as equivalent to 3 frames by `frame_density`")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vod = Path(args.vod)

    if args.mode == "score":
        result = report(Path(args.truth), out_dir)
        (out_dir / "headroom-result.json").write_text(json.dumps(result, indent=1))
        return 0

    profile = get_profile(args.profile)
    cues = cues_for(str(vod))
    duration = max(c.end for c in cues)
    tiles = tile_bounds(duration, args.tile)
    per_tile = 0 if args.no_frames else FRAMES_PER_TILE
    print(f"{vod.name} | {duration / 3600:.1f}h -> {len(tiles)} tiles "
          f"x {per_tile} frames | profile {profile.name}")

    frames_dir = None if args.no_frames else cache_frames(vod, tiles)
    if args.mode == "frames":
        return 0

    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)
    caps = probe_backend(backend)
    print(f"capabilities: {caps}")
    if not caps.json_object:
        raise SystemExit("backend cannot return JSON — check the endpoint and API key")
    if not args.no_frames and not caps.vision:
        raise SystemExit(
            "backend reports no vision — this experiment hands the model frames; "
            "scoring it blind would measure a different task"
        )

    for arm in args.arms.split(","):
        run_arm(arm, backend, profile, cues, tiles, frames_dir, out_dir / f"{arm}.jsonl")
        (out_dir / f"{arm}.manifest.json").write_text(
            json.dumps(
                run_manifest(
                    model=args.model, backend=args.engine, profile=profile.name,
                    prompt=ARMS[arm][1](profile, "", 0, args.tile),
                    capabilities=caps, extra={"arm": arm, "tiles": len(tiles)},
                ),
                indent=1,
            )
        )
    print("\nall arms done — run `score` next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
