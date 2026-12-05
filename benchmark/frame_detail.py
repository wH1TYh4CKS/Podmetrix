"""Is the picture unreadable, or is the model not looking?

`frame_density` showed that going from zero pictures to twelve moves the
headline by less than its own noise. Two explanations survive that result and
they call for opposite decisions:

  * **The model has no taste for this.** Nothing to buy. Stop spending here.
  * **We have been handing it an unreadable image.** Frames go in at 448px
    wide, which puts the streamer's facecam — where every reaction actually
    happens — in a box roughly sixty pixels across. A flinch on a sixty-pixel
    face is not a small signal, it is no signal, and a model that cannot see
    it would produce exactly the flat curve we measured.

Two arms separate them, both holding the picture *count* at three so nothing
here is confounded with density:

  * **width** — the same three frames at 448 (measured), 896 and 1344 px.
    If detail is the constraint, this is where it shows.
  * **burst** — three frames taken across two seconds at the tile's loudest
    moment, instead of spread across all ninety. Same cost, different
    information: a reaction is a *change between* frames, and frames thirty
    seconds apart cannot contain one. The loudest second is where the audio
    detector already says something happened.

Usage:
    python -m benchmark.frame_detail frames
    python -m benchmark.frame_detail run
    python -m benchmark.frame_detail score
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import time
from pathlib import Path

from benchmark.cache_key import video_id
from benchmark.full_flow import (
    TILE_SECONDS,
    tile_bounds,
    transcript_slice,
)
from benchmark.full_flow import (
    build_prompt as v1_prompt,
)
from benchmark.harness import probe_backend, run_manifest
from benchmark.judges import build_judge
from benchmark.prompt_headroom import (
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
DEFAULT_RMS = CACHE / "vod-a_rms_1s.json"
OUT_DIR = HERE / "detail"

FRAMES = 3
BURST_SECONDS = 2.0

# (label, width, burst) — 448/spread is `frame_density`'s 3-frame arm, rerun
# here so every number in this table comes from one session.
ARMS = (
    ("w448", 448, False),
    ("w896", 896, False),
    ("w1344", 1344, False),
    ("burst448", 448, True),
    ("burst896", 896, True),
)


def loudest_second(levels: list, start: float, end: float) -> float:
    """Second within [start, end) with the highest RMS.

    The burst has to be aimed at something. The audio detector is a weak
    ranker on its own (x1.02 on this material) but it is not being asked to
    rank here — only to say where inside ninety seconds the noise was, which
    is the one thing loudness is actually good for.
    """
    lo, hi = int(start), min(int(end), len(levels))
    if hi <= lo:
        return start
    window = levels[lo:hi]
    values = [v if isinstance(v, (int, float)) else v[-1] for v in window]
    return float(lo + max(range(len(values)), key=lambda i: values[i]))


def frame_times(start: float, end: float, count: int, burst: bool,
                levels: list | None) -> list[float]:
    """When to grab each frame: spread across the tile, or bunched at the peak."""
    if not burst:
        span = end - start
        return [start + span * (i + 0.5) / count for i in range(count)]
    centre = loudest_second(levels or [], start, end)
    first = max(start, min(centre, end - BURST_SECONDS))
    step = BURST_SECONDS / max(count - 1, 1)
    return [first + i * step for i in range(count)]


def grab(path: str, at: float, width: int) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{at:.2f}",
         "-i", path, "-frames:v", "1", "-vf", f"scale={width}:-2",
         "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True,
    )
    return proc.stdout


def arm_dir(vod: Path, label: str) -> Path:
    return CACHE / f"detail-{label}-{video_id(str(vod))}"


def cache_arm_frames(vod: Path, tiles, label: str, width: int, burst: bool,
                     levels: list | None) -> None:
    out = arm_dir(vod, label)
    out.mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(tiles):
        if (out / f"{i:04d}-{FRAMES - 1}.jpg").exists():
            continue
        for k, at in enumerate(frame_times(start, end, FRAMES, burst, levels)):
            blob = grab(str(vod), at, width)
            if blob:
                (out / f"{i:04d}-{k}.jpg").write_bytes(blob)
    print(f"  cached {label}")


def load_arm_frames(vod: Path, label: str, index: int) -> list[bytes]:
    return [p.read_bytes() for p in sorted(arm_dir(vod, label).glob(f"{index:04d}-*.jpg"))]


def run_arm(label: str, backend, profile, cues, tiles, vod: Path,
            out_path: Path) -> None:
    already = done_indexes(out_path)
    print(f"\n== {label} ({len(already)} cached)")
    with out_path.open("a") as fh:
        for i, (start, end) in enumerate(tiles):
            if i in already:
                continue
            prompt = v1_prompt(profile, transcript_slice(cues, start, end), start, end)
            t0 = time.time()
            verdict = score_tile(backend, prompt, load_arm_frames(vod, label, i))
            fh.write(json.dumps({"index": i, "start": start, "end": end,
                                 "seconds": round(time.time() - t0, 2), **verdict}) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"   [{i:>3}/{len(tiles)}] score={verdict['score']}")


def report(truth_path: Path, out_dir: Path) -> dict:
    truth = json.loads(truth_path.read_text())
    marks, total_edit = truth["marks"], truth["total_edit_seconds"]

    results = {}
    for label, width, burst in ARMS:
        path = out_dir / f"{label}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        duration = max(r["end"] for r in rows)
        m = arm_metrics(rows, marks, total_edit, duration)
        m["seconds_per_tile"] = st.mean([r.get("seconds", 0) for r in rows])
        m["width"], m["burst"] = width, burst
        if label == "w448":
            m["bootstrap_sd"] = bootstrap_lift_sd(rows, marks, total_edit, duration)
        results[label] = m

    print(f"\n{'arm':<10} {'px':>5} {'timing':>7} {'lift':>7} {'ranking':>8} "
          f"{'mean':>6} {'uniq':>5} {'fail':>6} {'sec':>6}")
    for label, m in results.items():
        print(f"{label:<10} {m['width']:>5} {'burst' if m['burst'] else 'spread':>7} "
              f"{m['lift']:>6.2f}x {m['spearman']:>8.3f} {m['score_mean']:>6.2f} "
              f"{m['score_distinct']:>5} {m['failure_rate']:>5.1%} "
              f"{m['seconds_per_tile']:>5.2f}s")

    noise = results.get("w448", {}).get("bootstrap_sd", 0.0)
    print(f"\nnoise floor (bootstrap SD at w448): {noise:.2f}x")
    base = results.get("w448")
    if base:
        for label, m in results.items():
            if label == "w448":
                continue
            d = m["lift"] - base["lift"]
            print(f"  {label:<10} vs w448: {d:+.2f}x "
                  + ("REAL" if abs(d) >= 2 * noise else "inside noise"))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["frames", "run", "score"])
    ap.add_argument("--vod", default=str(DEFAULT_VOD))
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH))
    ap.add_argument("--rms", default=str(DEFAULT_RMS))
    ap.add_argument("--profile", default="gaming")
    ap.add_argument("--engine", default="local")
    ap.add_argument("--base-url",
                    default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--arms", default=",".join(a[0] for a in ARMS))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vod = Path(args.vod)
    wanted = args.arms.split(",")

    if args.mode == "score":
        report(Path(args.truth), out_dir)
        return 0

    profile = get_profile(args.profile)
    cues = cues_for(str(vod))
    tiles = tile_bounds(max(c.end for c in cues), TILE_SECONDS)
    levels = json.loads(Path(args.rms).read_text()) if Path(args.rms).exists() else None
    print(f"{vod.name} -> {len(tiles)} tiles | arms {wanted}")

    if args.mode == "frames":
        for label, width, burst in ARMS:
            if label in wanted:
                cache_arm_frames(vod, tiles, label, width, burst, levels)
        return 0

    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)
    caps = probe_backend(backend)
    print(f"capabilities: {caps}")
    if not caps.vision:
        raise SystemExit("backend reports no vision — this experiment is about pictures")

    for label, width, burst in ARMS:
        if label not in wanted:
            continue
        run_arm(label, backend, profile, cues, tiles, vod, out_dir / f"{label}.jsonl")
        (out_dir / f"{label}.manifest.json").write_text(
            json.dumps(
                run_manifest(
                    model=args.model, backend=args.engine, profile=profile.name,
                    prompt=v1_prompt(profile, "", 0, TILE_SECONDS), capabilities=caps,
                    extra={"arm": label, "width": width, "burst": burst,
                           "frames": FRAMES, "tiles": len(tiles)},
                ),
                indent=1,
            )
        )
    print("\nall arms done — run `score` next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
