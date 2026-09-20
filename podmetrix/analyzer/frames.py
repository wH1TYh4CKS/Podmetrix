"""Keyframe sampling via ffmpeg."""

from __future__ import annotations

import subprocess


def sample_frames(video_path: str, seg, n: int = 3) -> list[bytes]:
    """Extract *n* evenly-spaced JPEG frames across segment *seg*.

    *seg* has ``.start`` / ``.end`` in seconds. Returns *n* JPEG byte strings.
    """
    span = seg.end - seg.start
    frames: list[bytes] = []
    for i in range(n):
        ts = seg.start + (i + 0.5) * span / n
        out = subprocess.run(
            ["ffmpeg", "-ss", f"{ts:.3f}", "-i", video_path,
             "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True, check=True,
        ).stdout
        frames.append(out)
    return frames
