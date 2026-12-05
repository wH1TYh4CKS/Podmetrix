"""P0a gate runner: current engine vs naive baseline on the same videos.

Usage:
    python -m benchmark.run_benchmark --ground-truth truth.json \
        --model <model> --base-url http://localhost:8080/v1 --output result.json

* Ground truth is HUMAN picks made BEFORE seeing any model output
  (architecture doc A1: the author marks good moments first). Schema:

      {"videos": [{"file": "path/or/name", "human_picks": [
          {"start": 100.5, "end": 130.2, "note": "optional why"}]}]}

* Transcripts and media durations are cached under `benchmark/.cache/`
  keyed by content identity (path+size+mtime hash), so identical stems in
  different dirs never collide and re-runs never re-transcribe.
* Preflight enforces the protocol set: 5-8 videos, at least one >= 2h
  (media duration via ffprobe; falls back to the transcript's last cue end
  when ffprobe is unavailable), all files present. `--skip-preflight`
  bypasses for benchmark mechanics work.
* Baseline runs under the SAME context budget as the engine (windowed
  when the transcript exceeds the single-shot budget) so the >= 20% lift
  is not rigged by truncation on the long video (architect loop 1), and
  hands back the same 3-6 picks per video, so the lift is not an artifact
  of pick count either (review B1).
* Both sides' picks pass the SAME mechanical filter before scoring
  (`valid_picks`: in-bounds, 30-180s, max 6) — the engine's windowed pass
  cleans its own output, so the baseline gets the same courtesy (B2).
* Sampling is pinned (`--temperature 0`, `--seed 0`) and recorded: at a
  server-default temperature the gate would measure sampling noise (B3).
* Gate (doc A1): pooled precision >= 60% AND >= 20% relative lift over the
  naive baseline, over a COMPLETE run — any failed video, or fewer than 5
  scored, fails the gate too (`apply_harness_guard`), so `result.json`
  never reads `gate: true` off a partial set. Exit codes: 0 = PASS,
  1 = FAIL, 2 = harness error (any video failed transcription/scoring).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from benchmark.baseline import baseline_picks_for
from benchmark.cache_key import video_id
from benchmark.metrics import (
    apply_harness_guard,
    f1,
    gate_verdict,
    pick_matches,
    pooled_precision,
    pooled_recall,
    precision,
    recall,
    valid_picks,
)
from podmetrix.analyzer.highlights import (
    pick_highlights,
    pick_highlights_windowed,
    should_chunk,
)
from podmetrix.analyzer.media import media_duration as probe_duration
from podmetrix.analyzer.transcript import (
    TRANSCRIPT_VERSION,
    TranscriptCue,
    transcribe,
)
from podmetrix.backends.local import LocalBackend

CACHE_DIR = Path(__file__).parent / ".cache"
LONG_VIDEO_SECONDS = 7200.0


def media_duration(path: str, cache_dir: Path = CACHE_DIR) -> float | None:
    """Media duration via ffprobe, cached per video id.

    ``cues[-1].end`` under-reports videos with a silent tail, which would
    make the preflight's <2h check and the highlight window wrong.
    """
    vid = video_id(path)
    cache = cache_dir / f"{vid}.duration.json"
    if cache.exists():
        try:
            return float(json.loads(cache.read_text())["duration"])
        except (ValueError, KeyError):
            pass
    value = probe_duration(path)
    if value is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"duration": value}))
    return value


def preflight(videos: list[dict]) -> None:
    """Enforce the protocol set: 5-10 videos, one >= 2h, files exist.

    Raises RuntimeError listing every violation. The >= 2h presence is the
    A9 long-video gate — a set of six 20-minute videos would pass a gate
    that never measured the flagship case.
    """
    problems: list[str] = []
    n = len(videos)
    if not 5 <= n <= 8:
        problems.append(f"{n} videos — protocol requires 5-8 (A1)")
    has_long = False
    for v in videos:
        path = v["file"]
        if not Path(path).exists():
            problems.append(f"missing file: {path}")
            continue
        d = media_duration(path)
        if d is None:
            # ffprobe unavailable: fall back to the transcript's last cue
            # end (under-reports silent tails, but beats no signal at all)
            try:
                cues = cues_for(path)
                d = cues[-1].end if cues else None
            except RuntimeError:
                d = None
        if d is not None and d >= LONG_VIDEO_SECONDS:
            has_long = True
    if not has_long:
        problems.append("no video >= 2h (7200s) — the A9 long-video case is "
                        "not in the set")
    if problems:
        raise RuntimeError("preflight failed:\n- " + "\n- ".join(problems))


def add_asr_args(ap) -> None:
    """Transcription knobs, for any run script that reads a transcript."""
    ap.add_argument("--asr-model", default=None,
                    help="faster-whisper model (default: small)")
    ap.add_argument("--asr-task", choices=["transcribe", "translate"], default=None,
                    help="translate = English out, for non-English commentary")
    ap.add_argument("--asr-device", default=None, help="cpu (default) or cuda")


def asr_options(args) -> dict:
    """Only the transcription knobs the caller actually set."""
    chosen = {"model": args.asr_model, "task": args.asr_task, "device": args.asr_device}
    return {k: v for k, v in chosen.items() if v is not None}


def transcript_tag(**options) -> str:
    """Cache suffix naming a non-default transcription.

    Two transcripts of the same file made by different models, or with
    translation on, are different inputs and must not share a cache entry —
    silently reusing whichever ran first would attribute one transcript's
    index quality to the other's settings.
    """
    return "".join(f".{k}-{v}" for k, v in sorted(options.items()) if v is not None)


def cues_for(path: str, **options) -> list[TranscriptCue]:
    """Transcript from cache or live transcription (runs once per file).

    *options* pass straight to `transcribe` (model, task, device, …) and are
    part of the cache identity.
    """
    cache = (CACHE_DIR /
             f"{video_id(path)}.v{TRANSCRIPT_VERSION}{transcript_tag(**options)}.cues.json")
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [TranscriptCue(**c) for c in raw]
    if not Path(path).exists():
        raise RuntimeError(f"missing video file: {path}")
    cues = transcribe(path, **options)
    if not cues:
        raise RuntimeError(f"transcription produced no cues: {path}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([c.model_dump() for c in cues]))
    return cues


def _pick_row(h: dict) -> dict | None:
    """One highlight row as {start, end} floats, or None when garbled.

    Dropping a garbled row (rather than raising) keeps a single bad line from
    killing a whole video, and happens identically on both sides.
    """
    if not isinstance(h, dict):
        return None
    try:
        start = float(h["start"])
        end = float(h["end"]) if h.get("end") is not None else start + 1.0
    except (KeyError, TypeError, ValueError):
        return None
    return {"start": start, "end": end}


def _picks_from(container: dict) -> list[dict]:
    """Normalize engine output (highlights list) into {start, end} rows."""
    rows = container.get("highlights")
    if not isinstance(rows, list):
        return []
    return [r for r in (_pick_row(h) for h in rows) if r is not None]


def run(
    cues: list[TranscriptCue],
    title: str,
    backend,
    criteria: str = "",
    duration: float | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Score one video's transcript with both engines. Returns (cur, base, meta).

    Both sides' raw picks pass through the same mechanical filter
    (`valid_picks`: bounds, 30-180s, max 6) before they are scored — the
    engine's windowed path applies part of that internally, so without it the
    baseline would be judged on output the engine is allowed to clean up
    (review B2). Raw and scored counts are both reported so a filter doing
    heavy lifting is visible in the result, not hidden.

    *duration* is the media duration (ffprobe); the last cue's end is only a
    fallback. Since VAD trims silence, a capture whose talking stops early now
    ends its transcript there — this file's cues end at 339s of a 1779s video,
    and using that as the duration tells the model three quarters of the video
    does not exist.
    """
    duration = max(duration or cues[-1].end, 1.0)
    chunked = should_chunk(cues)
    if chunked:
        cur = pick_highlights_windowed(cues, backend, duration, title, criteria)
    else:
        cur = pick_highlights(cues, backend, duration, title, criteria)
    cur_raw = _picks_from(cur)
    base_raw = _picks_from(
        {"highlights": baseline_picks_for(cues, backend, duration, title, criteria)}
    )
    cur_picks = valid_picks(cur_raw, duration)
    base_picks = valid_picks(base_raw, duration)
    meta = {
        "chunked": chunked,
        "duration": duration,
        "cur_raw": len(cur_raw),
        "base_raw": len(base_raw),
        "cur_dropped": len(cur_raw) - len(cur_picks),
        "base_dropped": len(base_raw) - len(base_picks),
        # a chunked run whose windows mostly failed still returns highlights,
        # ranked from whatever fraction survived — the number has to be on the
        # result row or nobody can tell that run apart from a clean one (C1)
        "windows": cur.get("_windows", 0),
        "windows_failed": cur.get("_windows_failed", 0),
    }
    return cur_picks, base_picks, meta


def video_row(name: str, cur: list[dict], base: list[dict], human: list[dict], meta: dict) -> dict:
    """One per-video line of the result table."""
    matched_cur, _ = pick_matches(cur, human)
    matched_base, _ = pick_matches(base, human)
    cur_p, base_p = precision(cur, human), precision(base, human)
    return {
        "video": name,
        "n_picks": len(cur),
        "n_human": len(human),
        "matched_cur": matched_cur,
        "matched_base": matched_base,
        "cur_precision": round(cur_p, 3),
        "cur_recall": round(recall(cur, human), 3),
        "cur_f1": round(f1(cur, human), 3),
        "base_precision": round(base_p, 3),
        "base_recall": round(recall(base, human), 3),
        "base_f1": round(f1(base, human), 3),
        "lift": round((cur_p - base_p) / base_p, 3) if base_p else None,
        "chunked": meta["chunked"],
        "duration": round(meta["duration"], 1),
        "cur_raw_picks": meta["cur_raw"],
        "base_raw_picks": meta["base_raw"],
        "cur_dropped": meta["cur_dropped"],
        "base_dropped": meta["base_dropped"],
        "windows": meta["windows"],
        "windows_failed": meta["windows_failed"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ground-truth", required=True, help="JSON truth file (schema above)")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--output", default="benchmark/result.json")
    ap.add_argument("--criteria", default="")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="pinned for both engines; at the server default (1.0) a 20%% "
             "lift gate measures sampling noise, not method",
    )
    ap.add_argument("--seed", type=int, default=0, help="sent when the server supports it")
    ap.add_argument(
        "--allow-thinking",
        action="store_true",
        help="stop sending chat_template_kwargs.enable_thinking=false; a "
             "reasoning model then narrates into `content` and the JSON "
             "parser sees prose (measured on Qwen3.6-27B: 350 thinking "
             "tokens, unparseable, vs 31 clean ones)",
    )
    args = ap.parse_args(argv)

    truth = json.loads(Path(args.ground_truth).read_text())
    backend = LocalBackend(
        args.base_url,
        args.model,
        args.api_key,
        temperature=args.temperature,
        seed=args.seed,
        extra_body=(
            {} if args.allow_thinking
            else {"chat_template_kwargs": {"enable_thinking": False}}
        ),
    )

    if not args.skip_preflight:
        preflight(truth["videos"])

    rows: list[dict] = []
    failures: list[dict] = []
    cur_pairs: list[tuple[list[dict], list[dict]]] = []
    base_pairs: list[tuple[list[dict], list[dict]]] = []

    for entry in truth["videos"]:
        name = Path(entry["file"]).stem
        try:
            cues = cues_for(entry["file"])
        except Exception as exc:
            failures.append({"video": name, "phase": "transcribe", "error": str(exc)})
            continue
        try:
            cur, base, meta = run(
                cues, name, backend,
                criteria=args.criteria, duration=media_duration(entry["file"]),
            )
        except Exception as exc:
            failures.append({"video": name, "phase": "score", "error": str(exc)})
            continue
        human = entry.get("human_picks", [])
        cur_pairs.append((cur, human))
        base_pairs.append((base, human))
        rows.append(video_row(name, cur, base, human, meta))

    cur_p = pooled_precision(cur_pairs)
    base_p = pooled_precision(base_pairs)
    cur_r = pooled_recall(cur_pairs)
    verdict = apply_harness_guard(
        gate_verdict(cur_p, base_p, cur_r), len(rows), len(failures)
    )

    result = {
        "gate": verdict["pass"],
        "checks": {
            **verdict["checks"],
            "pooled_cur_precision": round(cur_p, 3),
            "pooled_base_precision": round(base_p, 3),
            "pooled_cur_recall": round(cur_r, 3),
            "pooled_base_recall": round(pooled_recall(base_pairs), 3),
            "videos_scored": len(rows),
            "videos_failed": len(failures),
        },
        "per_video": rows,
        "failures": failures,
        "criteria": args.criteria,
        "run": {
            "model": args.model,
            "base_url": args.base_url,
            "temperature": args.temperature,
            "seed": args.seed,
            "preflight_skipped": bool(args.skip_preflight),
            "ground_truth": str(Path(args.ground_truth)),
        },
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print("\nGATE:", "PASS" if verdict["pass"] else "FAIL")
    for f in verdict["failures"]:
        print("  failing:", f)
    for f in failures:
        print("  harness error:", f)
    if failures:
        return 2
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())