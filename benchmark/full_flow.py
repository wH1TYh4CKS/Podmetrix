"""The whole product, end to end: transcript + frames + profile -> bookmarks.

Everything measured so far tested ONE signal at a time. This runs the pipeline
an MVP would actually ship: walk the raw VOD in fixed tiles, hand the model
each tile's transcript, a few frames from it, and the active profile, and let
it decide whether that stretch is worth bookmarking, which category it is, and
what happened in it.

Tiles are UNIFORM rather than audio-selected on purpose. Audio peaks are a
×1.02 (random) signal on compressed content, so seeding the model with them
would hide a model win behind a bad candidate set — and hide a model failure
behind a good one on gameplay. Uniform tiling asks the honest question: given
eyes, ears and a brief, can it find the moments an editor used?

Replies stream to JSONL so a run that dies at tile 300 resumes for free.

Usage:
    python -m benchmark.full_flow --vod benchmark/videos/vod-a.webm \
        --profile gaming --out benchmark/flow-vod-a.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

from podmetrix.analyzer.highlights import parse_highlights
from podmetrix.analyzer.profiles import get_profile
from benchmark.judges import LOCAL_KINDS, build_judge
from benchmark.run_benchmark import cues_for

TILE_SECONDS = 90.0
FRAMES_PER_TILE = 3
FRAME_WIDTH = 448


def tile_bounds(duration: float, tile: float = TILE_SECONDS):
    """Non-overlapping tiles covering the whole VOD."""
    edges = []
    start = 0.0
    while start < duration:
        edges.append((start, min(start + tile, duration)))
        start += tile
    return edges


def audio_bounds(rms_path: str, duration: float, profile):
    """Candidate windows from the loudness envelope, per the profile's tuning.

    The other half of the combined arm: instead of asking the model about every
    90 seconds of a 3.7h VOD, ask it only where the audio already says something
    happened. Cheaper, and on material with real dynamic range the detector is a
    genuinely good filter — but it inherits that detector's blind spots, which
    on flat conversational audio means inheriting nothing at all. Both arms get
    measured rather than assumed.
    """
    import json as _json

    from podmetrix.analyzer.audio import find_peaks, peaks_to_windows

    levels = _json.loads(Path(rms_path).read_text())
    settings = profile.peaks
    peaks = find_peaks(
        levels, quantile=settings.quantile, merge_gap=settings.merge_gap
    )
    windows = peaks_to_windows(
        peaks, duration,
        lead=settings.lead, tail=settings.tail,
        min_seconds=settings.min_seconds, max_seconds=settings.max_seconds,
    )
    return [(w.start, w.end) for w in windows]


def grab_frames(path: str, start: float, end: float, count: int = FRAMES_PER_TILE,
                width: int = FRAME_WIDTH):
    """JPEG bytes sampled across a tile, via fast-seek ffmpeg calls.

    `-ss` before `-i` seeks by keyframe without decoding the file up to that
    point, which is the difference between a 3.7h VOD taking minutes and
    taking hours.

    *width* is the scaled frame width. 448 is enough to see that a diver is
    diving, and not enough to read a HUD pickup notice — which is most of what
    a game VOD's events actually are, so it is a dial worth measuring rather
    than a constant.
    """
    frames = []
    span = end - start
    for i in range(count):
        at = start + span * (i + 0.5) / count
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{at:.2f}",
             "-i", path, "-frames:v", "1", "-vf", f"scale={width}:-2",
             "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True,
        )
        if proc.stdout:
            frames.append(proc.stdout)
    return frames


def transcript_slice(cues, start: float, end: float) -> str:
    """Timestamped lines inside a tile."""
    return "\n".join(
        f"[{int(c.start)}] {c.text}"
        for c in cues
        if c.end > start and c.start < end
    ) or "(no speech in this segment)"


def build_prompt(profile, text: str, start: float, end: float) -> str:
    """Ask for a bookmark judgement on ONE stretch, in the profile's terms.

    This is the v1 wording, restored on evidence. A later "rubric" variant
    added anchored score bands, a stated base rate ("about one stretch in
    five") and a forced evidence field. It fixed the symptom it targeted —
    scores had collapsed onto a single value of 6, and they did spread
    afterwards — but it made the model stingy rather than discerning, and
    discovery is what the product sells:

        gameplay  x2.32 -> x1.77      cooking  x1.46 -> x1.05

    So the anchors are gone again. The keep/drop decision is not made here at
    all: it is a threshold applied at scoring time (`score_flow`,
    `sweep_threshold`), which is where the best result in the project came
    from — rescoring this same v1 output at >=7 gives x3.12 at an 18-minute
    budget, for no extra inference.

    The `bookmark` boolean is asked for and recorded for the record only.
    Nothing selects on it.
    """
    categories = ", ".join(profile.bookmarks)
    return f"""You are helping a video editor review a long stream recording so \
they can skip straight to editing. Below is one {int(end - start)}-second \
stretch (from {int(start)}s to {int(end)}s): a few frames from it and its \
transcript.

{profile.brief()}

Is this stretch worth bookmarking for the editor, and how strong is it on a \
0-10 scale?

Reply with ONLY this JSON:
{{"bookmark": true or false, "score": 0-10, \
"category": one of [{categories}], \
"what_happened": "one sentence describing the actual event"}}

TRANSCRIPT:
{text}"""


def judge_tile(backend, profile, path, cues, start, end) -> dict:
    """One model verdict for one tile."""
    frames = grab_frames(path, start, end)
    content = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(f).decode()}"}}
        for f in frames
    ]
    content.append({"type": "text",
                    "text": build_prompt(profile, transcript_slice(cues, start, end),
                                         start, end)})
    raw = backend.chat_vision(content, max_tokens=300)
    try:
        data = parse_highlights(raw)
    except ValueError:
        return {"score": None, "bookmark": None, "category": None,
                "what_happened": f"unparseable: {raw[:80]!r}", "frames": len(frames)}
    # The model's own `bookmark` boolean is recorded but never selected on. The
    # keep/drop decision is a threshold applied at scoring time, so it can be
    # tuned — or swept — without paying for the whole run again. Generation
    # records judgement; selection is a separate, cheap, repeatable step.
    return {
        "score": data.get("score"),
        "bookmark": bool(data.get("bookmark")),
        "category": data.get("category"),
        "what_happened": str(data.get("what_happened", ""))[:200],
        "frames": len(frames),
    }


def done_tiles(out_path: Path) -> set[int]:
    """Tile indexes already written — makes a resumed run free."""
    if not out_path.exists():
        return set()
    seen = set()
    for line in out_path.read_text().splitlines():
        try:
            seen.add(json.loads(line)["index"])
        except (json.JSONDecodeError, KeyError):
            continue
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", required=True)
    ap.add_argument("--profile", default="gaming")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=LOCAL_KINDS, default="local",
                    help="which served model answers; --model overrides its name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--tile", type=float, default=TILE_SECONDS)
    ap.add_argument("--candidates", choices=["uniform", "audio"], default="uniform")
    ap.add_argument("--rms", default=None, help="RMS cache, required for --candidates audio")
    args = ap.parse_args()

    profile = get_profile(args.profile)
    cues = cues_for(args.vod)
    duration = max(c.end for c in cues)
    if args.candidates == "audio":
        if not args.rms:
            raise SystemExit("--candidates audio needs --rms")
        tiles = audio_bounds(args.rms, duration, profile)
    else:
        tiles = tile_bounds(duration, args.tile)
    out_path = Path(args.out)
    already = done_tiles(out_path)

    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)

    print(f"{args.vod} | {duration / 3600:.1f}h -> {len(tiles)} {args.candidates} "
          f"candidates | profile {profile.name} | engine {args.engine} | "
          f"{len(already)} cached")

    with out_path.open("a") as fh:
        for i, (start, end) in enumerate(tiles):
            if i in already:
                continue
            verdict = judge_tile(backend, profile, args.vod, cues, start, end)
            row = {"index": i, "start": start, "end": end, **verdict}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if (verdict["score"] or 0) >= 7:
                print(f"  [{i:>3}/{len(tiles)}] {start / 60:>6.1f}m "
                      f"{verdict['category']} ({verdict['score']}) "
                      f"{verdict['what_happened'][:70]}")

    print("done")


if __name__ == "__main__":
    main()
