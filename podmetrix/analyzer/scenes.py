"""Scene detection using PySceneDetect."""

from __future__ import annotations

from scenedetect import detect, open_video
from scenedetect.detectors import ContentDetector

from podmetrix.analyzer.segments import Segment


def detect_scenes(video_path: str, threshold: float = 32.0) -> list[Segment]:
    """Detect scenes in *video_path*, returning a contiguous list of segments.

    Default raised from PySceneDetect's stock 27.0 — fast-cut gameplay (HUD
    flashes, particle effects, camera whip) over-triggers at that level,
    fragmenting one real moment into many near-duplicate scenes.
    """
    scene_list = detect(video_path, ContentDetector(threshold=threshold))

    if not scene_list:
        # No cuts found — return a single segment spanning the whole video.
        video = open_video(video_path)
        return [Segment(start=0.0, end=video.duration.seconds)]

    return [
        Segment(start=start.seconds, end=end.seconds)
        for start, end in scene_list
    ]
