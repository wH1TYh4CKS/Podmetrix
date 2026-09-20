"""Cut one slice out of a VOD with its absolute timecode burned into the frame.

Marking needs two things a raw VOD does not give you: a file short enough that
opening it is not a decision, and a visible clock reading *VOD* time rather than
time-into-the-clip. Without the second one every mark needs mental arithmetic,
and arithmetic done sixty times while watching is where wrong timestamps come
from.

    python -m benchmark.make_slice \\
        --vod benchmark/videos/vod-a.webm --slice 20:00-30:00

Prints the path it wrote, ready to hand to `benchmark.mark_server`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from benchmark.mark_server import parse_slice
from benchmark.mark_writer import format_timecode

# Any monospace face will do; these are the two that exist on a stock Ubuntu
# box, and the box has no egress to fetch a third.
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf",
)


def find_font() -> str:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return path
    raise SystemExit("no monospace TTF found for the timecode overlay")


def timecode_filter(offset: float, font: str, size: int) -> str:
    """drawtext showing MM:SS in VOD time, not time into the extract.

    Built from `t` plus the offset rather than ffmpeg's `pts:hms` because the
    marks file wants `MM:SS`, and hms would print an hour field the parser then
    has to be trusted to read back the same way.
    """
    minutes = rf"%{{eif\:trunc((t+{offset})/60)\:d\:2}}"
    seconds = rf"%{{eif\:mod(trunc(t+{offset})\,60)\:d\:2}}"
    return (
        f"drawtext=fontfile={font}:text='{minutes}\\:{seconds}'"
        f":x=24:y=24:fontsize={size}:fontcolor=white"
        ":box=1:boxcolor=black@0.65:boxborderw=12"
    )


def build_command(vod: Path, out: Path, start: float, duration: float,
                  width: int, fps: int, font: str) -> list[str]:
    """Fast seek before -i, accurate trim after — a scrub copy, not a master."""
    chain = ",".join([
        f"scale={width}:-2",
        f"fps={fps}",
        timecode_filter(start, font, max(24, width // 29)),
    ])
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-ss", str(start), "-i", str(vod), "-t", str(duration),
        "-vf", chain,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-c:a", "aac", "-b:a", "96k",
        str(out),
    ]


def slice_name(vod: Path, start: float, end: float) -> str:
    label = f"{format_timecode(start)}-{format_timecode(end)}".replace(":", "")
    return f"{vod.stem}-slice-{label}.mp4"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vod", required=True)
    ap.add_argument("--slice", required=True, help="e.g. 20:00-30:00")
    ap.add_argument("--out-dir", default=None,
                    help="default: alongside the VOD, in slices/")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not on PATH")
    vod = Path(args.vod).expanduser().resolve()
    if not vod.exists():
        raise SystemExit(f"vod not found: {vod}")

    start, end = parse_slice(args.slice)
    out_dir = Path(args.out_dir) if args.out_dir else vod.parent / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / slice_name(vod, start, end)

    if out.exists():
        print(f"already cut: {out}")
        return 0

    print(f"cutting {format_timecode(start)}-{format_timecode(end)} from {vod.name}…")
    subprocess.run(
        build_command(vod, out, start, end - start, args.width, args.fps, find_font()),
        check=True,
    )
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"\nnext:\n  python -m benchmark.mark_server --video {out} "
          f"--slice {args.slice}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
