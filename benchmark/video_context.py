"""What is this video, before we start labelling it.

A vision model can describe a frame and cannot know it is Subnautica 2, that
the second voice is a co-streamer rather than an NPC, or that "the tree" is a
running joke. Left ungrounded it fills those gaps with plausible invention —
the first spot-check of the existing index found a co-streamer labelled an
"NPC", which no amount of looking at the frames would have fixed.

So one cheap pass up front builds a fact sheet from the material itself:
opening speech, a few frames spread across the runtime, and the filename. It
rides along in every later prompt.

Facts are allowed to be unknown. A header that guesses is worse than a header
that says "unknown", because every one of the 148 later prompts inherits the
guess and confidently builds on it.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from benchmark.judges import LOCAL_KINDS
from podmetrix.analyzer.highlights import parse_highlights

CONTEXT_FRAMES = 6
OPENING_SECONDS = 240.0
UNKNOWN = "unknown"
FIELDS = ("what", "who", "format", "recurring")


def context_prompt(filename: str, opening: str) -> str:
    """Ask for a fact sheet, with permission to not know."""
    return f"""These frames are sampled across one long video, and below is the \
first few minutes of what was said in it.

Filename: {filename}

Opening speech:
{opening or "(no speech)"}

Work out what this video IS, so that someone labelling its moments later does \
not have to guess. Answer only from the frames and the speech in front of you.

Where you cannot tell, write "unknown". A wrong guess here is worse than an \
admission — everything labelled later inherits it. In particular: do not \
invent a game title you cannot see or hear named, and do not decide whether \
another voice is a real person or a character in the game unless it is clear.

Reply with ONLY this JSON:
{{"what": "the game, activity or subject", \
"who": "who is present and how they relate (streamer, co-streamer, chat, \
in-game characters)", \
"format": "what kind of video this is", \
"recurring": "names, jokes, objectives that keep coming up"}}"""


def brief(context: dict | None) -> str:
    """The header as it appears inside a labelling prompt.

    Unknown fields are dropped rather than printed as "unknown: unknown",
    which reads to a model as a fact about the video.
    """
    if not context:
        return ""
    lines = [
        f"  {field}: {context[field]}"
        for field in FIELDS
        if str(context.get(field, "")).strip().lower() not in ("", UNKNOWN)
    ]
    if not lines:
        return ""
    return "WHAT THIS VIDEO IS:\n" + "\n".join(lines)


def normalise(reply: dict) -> dict:
    """Keep the known fields, drop everything else the model volunteered."""
    return {
        field: str(reply.get(field, UNKNOWN)).strip() or UNKNOWN for field in FIELDS
    }


def build_context(backend, vod: str, cues, frame_times: list[float]) -> dict:
    """One model call: frames + opening speech -> fact sheet."""
    from benchmark.full_flow import grab_frames

    frames = []
    for at in frame_times:
        frames.extend(grab_frames(vod, at, at + 1.0, count=1))
    opening = " ".join(c.text for c in cues if c.start < OPENING_SECONDS)[:2000]
    content = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(f).decode()}"}}
        for f in frames
    ]
    content.append(
        {"type": "text", "text": context_prompt(Path(vod).name, opening)}
    )
    return normalise(parse_highlights(backend.chat_vision(content, max_tokens=400)))


def spread(duration: float, count: int = CONTEXT_FRAMES) -> list[float]:
    """Frame times spread across the runtime, skipping the very edges."""
    return [duration * (i + 0.5) / count for i in range(count)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=LOCAL_KINDS, default="local",
                    help="which served model answers; --model overrides its name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)

    from benchmark.judges import build_judge
    from benchmark.run_benchmark import add_asr_args, asr_options, cues_for

    add_asr_args(ap)
    args = ap.parse_args()

    cues = cues_for(args.vod, **asr_options(args))
    duration = max(c.end for c in cues)
    backend = build_judge(args.engine, args.model, args.base_url, args.api_key)
    context = build_context(backend, args.vod, cues, spread(duration))
    Path(args.out).write_text(json.dumps(context, indent=2))
    print(json.dumps(context, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
