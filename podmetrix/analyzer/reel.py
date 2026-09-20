"""Highlight-reel assembly via ffmpeg — pure video logic, no HTTP concerns."""

import subprocess
import tempfile
from pathlib import Path

from podmetrix.analyzer.bookmarks import Bookmark, select_reel

CLIP_SECONDS = 6.0
EXTRACT_TIMEOUT = 180.0
CONCAT_TIMEOUT = 120.0


class ReelError(Exception):
    """ffmpeg is missing or failed while assembling a reel."""


def extract_clip(
    video_path: str, start: float, dest: Path, clip_seconds: float = CLIP_SECONDS
) -> None:
    """Cut one clip_seconds-long segment starting at *start* into *dest*."""
    try:
        subprocess.run(
            # argv-style, never shell=True — video_path/dest are user data
            ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", video_path,
             "-t", f"{clip_seconds:.3f}", "-c:v", "libx264", "-preset", "veryfast",
             "-c:a", "aac", "-movflags", "+faststart", str(dest)],
            check=True, capture_output=True, timeout=EXTRACT_TIMEOUT,
        )
    except FileNotFoundError:
        raise ReelError("ffmpeg not installed")
    except subprocess.CalledProcessError as e:
        raise ReelError(f"ffmpeg failed: {e.stderr.decode()[-300:]}")


def concat_clips(segments: list[Path], dest: Path) -> None:
    """Lossless-concat pre-cut *segments* (same codec/container) into *dest*."""
    listf = segments[0].parent / "list.txt"
    listf.write_text("".join(f"file '{s}'\n" for s in segments))
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listf),
             "-c", "copy", "-movflags", "+faststart", str(dest)],
            check=True, capture_output=True, timeout=CONCAT_TIMEOUT,
        )
    except subprocess.CalledProcessError as e:
        raise ReelError(f"reel concat failed: {e.stderr.decode()[-300:]}")


def build_reel(
    video_path: str, bookmarks: list[Bookmark], seconds: float = 60.0
) -> tuple[Path, int]:
    """Pick top-scored bookmarks, cut+concat into one reel.

    Returns (reel_path, clip_count). Raises ValueError if there's nothing to
    assemble, ReelError if ffmpeg is missing or fails.
    """
    picked = select_reel(bookmarks, seconds=seconds, clip=CLIP_SECONDS)
    if not picked:
        raise ValueError("no highlights to assemble")

    tmp = Path(tempfile.mkdtemp(prefix="podmetrix_reel_"))
    segments = []
    for i, b in enumerate(picked):
        seg = tmp / f"seg{i:03d}.mp4"
        start = max(0.0, b.time - 1.0)
        extract_clip(video_path, start, seg)
        segments.append(seg)

    reel_path = tmp / "reel.mp4"
    concat_clips(segments, reel_path)
    return reel_path, len(picked)
