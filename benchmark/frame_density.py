"""How many frames does the model need before it stops being half-blind?

`prompt_headroom` closed the question of wording: five instructions spanning a
one-liner to an anchored rubric all landed inside the measurement's own noise,
and every one of them topped out at a rank correlation near 0.33. That is the
signature of a model that cannot see enough, not one that was asked badly.

This tests the thing that ceiling points at. One variable: how many frames come
with each 90-second stretch. Everything else — prompt, tiles, model, sampling,
truth, budget, threshold — is held at what `prompt_headroom` used.

The 0-frame arm is the important one. If a model given no pictures scores like
a model given three, the eyes were never being used, and buying more of them
is buying nothing. It is the cheapest possible refutation of this whole line,
so it runs first.

Frames per arm are sampled at that arm's own even spacing rather than by
subsampling a bigger set, because the 3-frame arm has to reproduce production's
exact sampling positions to be the bridge back to earlier numbers.

Usage:
    llmw use Qwen/Qwen3.8-27B --tp 4 --pp 1 --max-model-len 32768
    python -m benchmark.frame_density frames        # extract, once
    python -m benchmark.frame_density run
    python -m benchmark.frame_density score
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time
from pathlib import Path

from benchmark.cache_key import video_id
from benchmark.full_flow import (
    TILE_SECONDS,
    build_prompt as v1_prompt,
    tile_bounds,
    transcript_slice,
)
from benchmark.harness import probe_backend, run_manifest
from benchmark.judges import build_judge
from benchmark.prompt_headroom import (
    BUDGET_MIN,
    THRESHOLD,
    arm_metrics,
    bootstrap_lift_sd,
    done_indexes,
    score_tile,
)
from benchmark.run_benchmark import cues_for
from podmetrix.analyzer.profiles import get_profile

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
DEFAULT_VOD = HERE / "videos" / "vod-a.webm"
DEFAULT_TRUTH = HERE / "truth-vod-a-weighted.json"
OUT_DIR = HERE / "density"
FRAME_WIDTH = 448

# The manipulated variable. 3 is production; 0 is the refutation arm.
FRAME_COUNTS = (0, 1, 3, 6, 12)


def grab_frames_at(path: str, start: float, end: float, count: int) -> list[bytes]:
    """`count` JPEGs evenly spaced across a tile, same geometry as production.

    Sampling positions are (i + 0.5) / count across the span — identical to
    `full_flow.grab_frames`, so the 3-frame arm here is byte-comparable with
    every earlier run.
    """
    import subprocess

    frames = []
    span = end - start
    for i in range(count):
        at = start + span * (i + 0.5) / count
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{at:.2f}",
             "-i", path, "-frames:v", "1", "-vf", f"scale={FRAME_WIDTH}:-2",
             "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True,
        )
        if proc.stdout:
            frames.append(proc.stdout)
    return frames


def density_dir(vod: Path, count: int) -> Path:
    return CACHE / f"frames{count}-{video_id(str(vod))}"


def cache_density_frames(vod: Path, tiles, counts=FRAME_COUNTS) -> None:
    """Extract each arm's frames once. Resumable; 0 needs no files."""
    for count in counts:
        if count == 0:
            continue
        out = density_dir(vod, count)
        out.mkdir(parents=True, exist_ok=True)
        for i, (start, end) in enumerate(tiles):
            if (out / f"{i:04d}-{count - 1}.jpg").exists():
                continue
            for k, blob in enumerate(grab_frames_at(str(vod), start, end, count)):
                (out / f"{i:04d}-{k}.jpg").write_bytes(blob)
        print(f"  cached {count}-frame set -> {out.name}")


def load_density_frames(vod: Path, count: int, index: int) -> list[bytes]:
    if count == 0:
        return []
    d = density_dir(vod, count)
    return [p.read_bytes() for p in sorted(d.glob(f"{index:04d}-*.jpg"))]


def run_arm(count: int, backend, profile, cues, tiles, vod: Path,
            out_path: Path) -> None:
    """Score every tile with `count` frames attached. Records call latency —
    more eyes cost more seconds, and the knee is a business number."""
    already = done_indexes(out_path)
    print(f"\n== {count} frames/tile ({len(already)} cached)")
    with out_path.open("a") as fh:
        for i, (start, end) in enumerate(tiles):
            if i in already:
                continue
            prompt = v1_prompt(profile, transcript_slice(cues, start, end), start, end)
            t0 = time.time()
            verdict = score_tile(backend, prompt, load_density_frames(vod, count, i))
            row = {"index": i, "start": start, "end": end,
                   "seconds": round(time.time() - t0, 2), **verdict}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"   [{i:>3}/{len(tiles)}] score={verdict['score']} "
                      f"{row['seconds']}s")


def report(truth_path: Path, out_dir: Path) -> dict:
    from benchmark.prompt_headroom import spearman, tile_edit_seconds

    truth = json.loads(truth_path.read_text())
    marks, total_edit = truth["marks"], truth["total_edit_seconds"]

    results = {}
    for count in FRAME_COUNTS:
        path = out_dir / f"f{count}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        duration = max(r["end"] for r in rows)
        m = arm_metrics(rows, marks, total_edit, duration)
        m["seconds_per_tile"] = st.mean([r.get("seconds", 0) for r in rows])
        if count == 3:
            m["bootstrap_sd"] = bootstrap_lift_sd(rows, marks, total_edit, duration)
        results[count] = m

    print(f"\n{'frames':>7} {'lift':>7} {'ranking':>8} {'mean':>6} {'sd':>5} "
          f"{'uniq':>5} {'fail':>6} {'sec/tile':>9}")
    for count, m in results.items():
        print(f"{count:>7} {m['lift']:>6.2f}x {m['spearman']:>8.3f} "
              f"{m['score_mean']:>6.2f} {m['score_sd']:>5.2f} "
              f"{m['score_distinct']:>5} {m['failure_rate']:>5.1%} "
              f"{m['seconds_per_tile']:>8.2f}s")

    noise = results.get(3, {}).get("bootstrap_sd", 0.0)
    print(f"\nnoise floor (bootstrap SD at 3 frames): {noise:.2f}x")
    if 0 in results and 3 in results:
        blind_gap = results[3]["lift"] - results[0]["lift"]
        print(f"eyes actually used? 3-frame minus 0-frame = {blind_gap:+.2f}x "
              + ("— real" if abs(blind_gap) >= 2 * noise else "— inside noise"))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["frames", "run", "score"])
    ap.add_argument("--vod", default=str(DEFAULT_VOD))
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH))
    ap.add_argument("--profile", default="gaming")
    ap.add_argument("--engine", default="local")
    # Default to the served endpoint's own env (`eval $(llmw env)`). An
    # unauthenticated probe fails as `json: BackendError` and reads exactly
    # like a model with no vision tower — one wasted run already went that way.
    ap.add_argument("--base-url",
                    default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--counts", default=",".join(str(c) for c in FRAME_COUNTS))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vod = Path(args.vod)
    counts = [int(c) for c in args.counts.split(",")]

    if args.mode == "score":
        report(Path(args.truth), out_dir)
        return 0

    profile = get_profile(args.profile)
    cues = cues_for(str(vod))
    tiles = tile_bounds(max(c.end for c in cues), TILE_SECONDS)
    print(f"{vod.name} -> {len(tiles)} tiles | frame counts {counts}")

    if args.mode == "frames":
        cache_density_frames(vod, tiles, counts)
        return 0

    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)
    caps = probe_backend(backend)
    print(f"capabilities: {caps}")
    if not caps.vision:
        raise SystemExit(
            f"{args.model} reports no vision — this experiment is about frames; "
            "serve a model whose vision tower is actually live"
        )

    for count in counts:
        run_arm(count, backend, profile, cues, tiles, vod, out_dir / f"f{count}.jsonl")
        (out_dir / f"f{count}.manifest.json").write_text(
            json.dumps(
                run_manifest(
                    model=args.model, backend=args.engine, profile=profile.name,
                    prompt=v1_prompt(profile, "", 0, TILE_SECONDS),
                    capabilities=caps,
                    extra={"frames_per_tile": count, "tiles": len(tiles)},
                ),
                indent=1,
            )
        )
    print("\nall arms done — run `score` next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
