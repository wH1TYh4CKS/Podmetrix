"""Export writers for Podmetrix bookmarks."""

import csv
import io
import json
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

if TYPE_CHECKING:
    from podmetrix.analyzer.bookmarks import Bookmark


def _hms(t: float) -> str:
    """Format seconds as MM:SS (zero-padded, minutes can exceed 59)."""
    total_seconds = int(t)
    mm = total_seconds // 60
    ss = total_seconds % 60
    return f"{mm:02d}:{ss:02d}"


def _tc(t: float, fps: int = 25) -> str:
    """Format seconds as EDL timecode HH:MM:SS:FF."""
    total = int(t)
    hh = total // 3600
    mm = (total % 3600) // 60
    ss = total % 60
    ff = int((t % 1) * fps)
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def youtube_chapters(bms: list["Bookmark"], fps: int = 25) -> str:
    """YouTube chapter format — first chapter MUST be at 00:00."""
    sorted_bms = sorted(bms, key=lambda b: b.time)
    lines: list[str] = []
    if not sorted_bms or _hms(sorted_bms[0].time) != "00:00":
        lines.append("00:00 Intro")
    for bm in sorted_bms:
        lines.append(f"{_hms(bm.time)} {bm.title}")
    return "\n".join(lines)


def csv_generic(bms: list["Bookmark"], fps: int = 25) -> str:
    """Generic CSV export with timecode column."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["time_seconds", "timecode", "title", "score", "reason"])
    for bm in bms:
        writer.writerow([bm.time, _tc(bm.time, fps), bm.title, bm.score, bm.reason])
    return buf.getvalue()


def resolve_edl(bms: list["Bookmark"], fps: int = 25) -> str:
    """DaVinci Resolve EDL with markers."""
    lines = ["TITLE: Podmetrix Markers", "FCM: NON-DROP FRAME"]
    sorted_bms = sorted(bms, key=lambda b: b.time)
    for i, bm in enumerate(sorted_bms, start=1):
        idx = f"{i:03d}"
        tc = _tc(bm.time, fps)
        lines.append(f"{idx}  {idx}      V     C        {tc} {tc} {tc} {tc}")
        lines.append(f"* {bm.title}")
    return "\n".join(lines)


def premiere_csv(bms: list["Bookmark"], fps: int = 25) -> str:
    """Premiere marker CSV.

    Description carries the bookmark's reason — the stretch a moment sits in,
    or the events inside a span. Premiere shows it when a marker is opened, so
    it is where the context belongs; leaving it blank threw that away.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Marker Name", "Description", "In", "Out", "Duration", "Marker Type"])
    for bm in bms:
        span = max((bm.end or bm.time) - bm.time, 0.0)
        writer.writerow([bm.title, bm.reason, _tc(bm.time, fps),
                         _tc(bm.time + span, fps), _tc(span, fps), "Comment"])
    return buf.getvalue()


def raw_json(bms: list["Bookmark"], fps: int = 25) -> str:
    """JSON export of bookmark data."""
    return json.dumps([bm.model_dump() for bm in bms], indent=2)


def fcpxml_markers(bms: list["Bookmark"], fps: int = 25) -> str:
    """Final Cut Pro XML with markers (also imports into DaVinci Resolve).

    Emits a single gap on the spine carrying one <marker> per bookmark. Times are
    rational frame counts at *fps* (e.g. 5.0s @25 -> "125/25s").
    """
    sorted_bms = sorted(bms, key=lambda b: b.time)
    last = sorted_bms[-1].time if sorted_bms else 0.0
    total_frames = int(round((last + 2) * fps))  # pad so markers sit inside span

    markers = []
    for bm in sorted_bms:
        f = int(round(bm.time * fps))
        markers.append(
            f'          <marker start="{f}/{fps}s" duration="1/{fps}s" '
            f'value="{escape(bm.title, {chr(34): "&quot;"})}"/>'
        )
    markers_xml = "\n".join(markers)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
  <resources>
    <format id="r1" name="PodmetrixFormat" frameDuration="1/{fps}s" width="1920" height="1080"/>
  </resources>
  <library>
    <event name="Podmetrix">
      <project name="Podmetrix Markers">
        <sequence format="r1" duration="{total_frames}/{fps}s" tcStart="0s" tcFormat="NDF">
          <spine>
            <gap name="Timeline" offset="0s" start="0s" duration="{total_frames}/{fps}s">
{markers_xml}
            </gap>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""


EXPORTERS = {
    "youtube": youtube_chapters,
    "csv": csv_generic,
    "edl": resolve_edl,
    "premiere": premiere_csv,
    "json": raw_json,
    "fcpxml": fcpxml_markers,
}
