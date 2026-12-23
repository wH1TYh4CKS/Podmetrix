"""Index the whole video: every stretch gets a label, a rank, and its events.

The output shape the product actually needs. `full_flow` writes one summary
sentence per tile, which reads well and hides things — a stretch holding a
fish, a joke and a death is compressed into whichever the model found most
interesting, and the other two are gone. Here a stretch keeps its bullets:

    1:04:30 – 1:07:00   fun time with friends            rank 8
                        • 1:04:52  caught a fish
                        • 1:05:30  masayoshi jokes about the tank
                        • 1:06:40  john died to an attack, everyone screamed

Two deliberate differences from `full_flow`'s prompt:

* **A grounding header** (`video_context`) rides along, because an ungrounded
  model invents the things it cannot know — the first audit of the old index
  found a co-streamer described as an "NPC".
* **Bullets carry their own timestamps**, taken from the transcript lines in
  front of the model rather than estimated, and clamped to the span on the way
  in. A timestamp nobody can trust is worse than no timestamp.

Dull stretches are labelled too, and that is the point: a gap in the index
would be indistinguishable from a failure, and the editor could not tell
"nothing happened here" from "we missed it".

Usage:
    python -m benchmark.event_index --vod benchmark/videos/vod-a.webm \
        --profile gaming --context benchmark/context-vod-a.json \
        --out benchmark/index-vod-a.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from benchmark.full_flow import (
    FRAME_WIDTH,
    FRAMES_PER_TILE,
    TILE_SECONDS,
    done_tiles,
    grab_frames,
    tile_bounds,
    transcript_slice,
)
from benchmark.judges import LOCAL_KINDS, build_judge
from benchmark.video_context import brief as context_brief
from podmetrix.analyzer.highlights import parse_highlights
from podmetrix.analyzer.media import media_duration
from podmetrix.analyzer.profiles import get_profile

MAX_EVENTS = 6
MAX_EVENT_CHARS = 160


def build_prompt(profile, context: dict | None, text: str,
                 start: float, end: float, has_frames: bool = True,
                 max_events: int = MAX_EVENTS) -> str:
    """Ask for a label, a rank, and the events inside one stretch.

    *has_frames* must match what is actually attached. Telling a model it has
    frames it was never sent invites it to narrate pictures it cannot see —
    which would make a vision ablation measure prompt wording rather than
    vision. The wording difference is itself a confound, and the smaller one.
    """
    categories = ", ".join(profile.bookmarks)
    header = context_brief(context)
    sources = ("a few frames from it and its transcript" if has_frames
               else "its transcript, and no pictures")
    seeing = ("Only state what you can actually see in the frames or hear in "
              "the transcript. If you are unsure what something is, describe "
              "what it looks like rather than naming it."
              if has_frames else
              "Only state what you can actually hear in the transcript. You "
              "cannot see this video, so do not describe anything visual.")
    # The event budget is a measured dial, not decoration: at the default of 6
    # a 90-second stretch cannot physically emit what a human marking the same
    # stretch writes down, so a low recall score would be reporting the ration
    # rather than the model's sight.
    density = (
        'List what happens in this stretch, as separate events. Most stretches '
        'hold one or two; some hold none, and "nothing happens here" is a '
        'useful, correct answer that stops the editor going back to check.'
        if max_events <= MAX_EVENTS else
        f'List what happens in this stretch, as separate events, up to '
        f'{max_events} of them. Be exhaustive and granular: log every distinct '
        f'action, pickup, arrival, death and reaction separately, including '
        f'small ones and ones nobody comments on out loud. A stretch where '
        f'genuinely nothing happens should still say so, but assume a busy '
        f'stretch holds many events rather than a few.'
    )
    timing = ("Each event's time must come from the transcript line it belongs "
              "to, or from the stretch's own start when it is something you "
              "only saw."
              if has_frames else
              "Each event's time must come from the transcript line it belongs to.")
    return f"""You are indexing a long stream recording so its editor never has \
to watch it again. Below is one {int(end - start)}-second stretch (from \
{int(start)}s to {int(end)}s): {sources}, whose \
lines are prefixed with their time in seconds.

{header}

{profile.brief()}

{density}

Rules, in order of importance:

1. {seeing}
2. Do not invent names. Refer to people the way the transcript does, and do \
not decide someone is a game character unless that is clear.
3. {timing}

Then rate the whole stretch 0-10 for how likely an editor is to use something \
from it, and give it a short label they can scan.

Reply with ONLY this JSON:
{{"label": "a few words an editor can scan", \
"score": 0-10, \
"category": one of [{categories}], \
"events": [{{"at": seconds, "text": "what happened"}}]}}

TRANSCRIPT:
{text}"""


def clean_events(events, start: float, end: float,
                 max_events: int = MAX_EVENTS) -> list[dict]:
    """Keep well-formed bullets, clamp their times into the stretch.

    A model that answers with a timestamp outside the window it was shown is
    guessing; clamping keeps the bullet (the event is probably real) while
    refusing to pass on a precision that was never earned.
    """
    cleaned = []
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            continue
        text = str(event.get("text", "")).strip()[:MAX_EVENT_CHARS]
        if not text:
            continue
        cleaned.append({"at": _clamp_time(event.get("at"), start, end), "text": text})
        if len(cleaned) == max_events:
            break
    return cleaned


def _clamp_time(value, start: float, end: float) -> float | None:
    """Seconds inside the stretch, or None when the model gave nothing usable."""
    try:
        at = float(value)
    except (TypeError, ValueError):
        return None
    return min(max(at, start), end)


def row_from_reply(raw: str, start: float, end: float, frames: int,
                   max_events: int = MAX_EVENTS) -> dict:
    """Model reply -> one index row, or a row that says the reply was unusable."""
    try:
        data = parse_highlights(raw)
    except ValueError:
        return {"start": start, "end": end, "label": None, "score": None,
                "category": None, "events": [], "frames": frames,
                "error": f"unparseable: {raw[:80]!r}"}
    return {
        "start": start,
        "end": end,
        "label": str(data.get("label", ""))[:80] or None,
        "score": data.get("score"),
        "category": data.get("category"),
        "events": clean_events(data.get("events"), start, end, max_events),
        "frames": frames,
    }


def index_tile(backend, profile, context, path, cues, start, end,
               frames_per_tile: int = FRAMES_PER_TILE,
               max_events: int = MAX_EVENTS, width: int = FRAME_WIDTH) -> dict:
    """One stretch of video -> one indexed row.

    *frames_per_tile* is the vision sampling rate. The default of 3 per 90s is
    one picture every 30 seconds, which is thin for footage whose commentary is
    sparse — there the frames are carrying the index, not decorating it.
    """
    frames = grab_frames(path, start, end, frames_per_tile, width)
    content = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(f).decode()}"}}
        for f in frames
    ]
    content.append({
        "type": "text",
        "text": build_prompt(profile, context,
                             transcript_slice(cues, start, end), start, end,
                             max_events=max_events),
    })
    # The reply cap scales with the budget, otherwise asking for 12 events and
    # allowing 600 tokens truncates the JSON mid-array and the run scores a
    # parse failure as a blind spot.
    return row_from_reply(
        backend.chat_vision(content, max_tokens=max(600, 120 * max_events)),
        start, end, len(frames), max_events)


def index_tile_blind(backend, profile, context, cues, start, end,
                     max_events: int = MAX_EVENTS) -> dict:
    """Same stretch, transcript only — the ablation arm.

    Its purpose is to price the vision layer: if the blind index says the same
    things as the seeing one, the frames (and the vision model they require)
    are not paying for themselves.
    """
    prompt = build_prompt(profile, context, transcript_slice(cues, start, end),
                          start, end, has_frames=False, max_events=max_events)
    return row_from_reply(
        backend.chat_text(prompt, max_tokens=max(600, 120 * max_events)),
        start, end, 0, max_events)


def tiles_in_slices(tiles, slices) -> list[tuple[int, tuple[float, float]]]:
    """Only the stretches a human marked, keeping their original tile numbers.

    Indexing 3.7 hours to check 30 marked minutes spends an hour of GPU on
    footage no number depends on. Original indexes are preserved so a later
    full run resumes into the same file instead of duplicating these rows.
    """
    return [
        (i, (start, end))
        for i, (start, end) in enumerate(tiles)
        if any(s.end > start and s.start < end for s in slices)
    ]


def vod_duration(vod: str, cues) -> float:
    """File length from ffprobe; the last cue's end only if probing fails.

    A recording that ends in silence has no cue there, and indexing only up to
    the last cue would leave that ending off the map.
    """
    probed = media_duration(vod)
    if probed:
        return probed
    return max((c.end for c in cues), default=0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", required=True)
    ap.add_argument("--profile", default="gaming")
    ap.add_argument("--out", required=True)
    ap.add_argument("--marks", default=None,
                    help="index only the stretches declared in this marks file")
    ap.add_argument("--context", default=None,
                    help="JSON from video_context; omit to run ungrounded")
    ap.add_argument("--tile", type=float, default=TILE_SECONDS)
    ap.add_argument("--no-frames", action="store_true",
                    help="ablation: index from the transcript alone, no pictures")
    ap.add_argument("--frames", type=int, default=FRAMES_PER_TILE,
                    help="frames sampled per stretch (default 3 = one per 30s)")
    ap.add_argument("--max-events", type=int, default=MAX_EVENTS,
                    help="event budget per stretch (default 6); above it the "
                         "prompt asks for an exhaustive log instead of a few")
    ap.add_argument("--width", type=int, default=FRAME_WIDTH,
                    help="frame width in px (default 448); HUD text needs more")
    ap.add_argument("--engine", choices=LOCAL_KINDS, default="local",
                    help="which served model answers; --model overrides its name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)

    from benchmark.run_benchmark import add_asr_args, asr_options, cues_for

    add_asr_args(ap)
    args = ap.parse_args()

    profile = get_profile(args.profile)
    context = json.loads(Path(args.context).read_text()) if args.context else None
    cues = cues_for(args.vod, **asr_options(args))
    duration = vod_duration(args.vod, cues)
    numbered = list(enumerate(tile_bounds(duration, args.tile)))
    if args.marks:
        from benchmark.marks import load_marks

        numbered = tiles_in_slices([t for _, t in numbered], load_marks(args.marks).slices)
    out_path = Path(args.out)
    already = done_tiles(out_path)

    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)

    print(f"{args.vod} | {duration / 3600:.1f}h -> {len(numbered)} stretches"
          f"{' (marked slices only)' if args.marks else ''} | "
          f"profile {profile.name} | context {'on' if context else 'OFF'} | "
          f"engine {args.engine} | frames {'OFF' if args.no_frames else args.frames} "
          f"@{args.width}px | budget {args.max_events} | "
          f"{len(already)} cached")

    with out_path.open("a") as fh:
        for i, (start, end) in numbered:
            if i in already:
                continue
            indexed = (
                index_tile_blind(backend, profile, context, cues, start, end,
                                 args.max_events)
                if args.no_frames
                else index_tile(backend, profile, context, args.vod, cues,
                                start, end, args.frames, args.max_events,
                                args.width)
            )
            row = {"index": i, **indexed}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            events = "; ".join(e["text"] for e in row["events"]) or "(nothing)"
            # flushed: a redirected run is otherwise silent for its whole
            # length, and "no output" is indistinguishable from "hung"
            print(f"  [{i:>3}/{len(numbered)}] {start / 60:>6.1f}m ({row['score']}) "
                  f"{row['label']}: {events[:80]}", flush=True)

    print("done")


if __name__ == "__main__":
    main()
