"""Turn marks made in the browser into lines the marks file can hold.

Kept apart from the HTTP server on purpose: formatting a timecode and splicing
a block into a text file are the parts worth testing, and neither needs a
socket. The server does transport, this does the writing.

Every line produced here is fed back through `marks.parse_line` before it is
allowed near the real file. A marking tool that writes something the parser
later rejects wastes the one expensive input in the whole benchmark — an hour
of somebody actually watching the video — so the round-trip is not optional.
"""

from __future__ import annotations

from pathlib import Path

from benchmark.marks import (
    SLICE_RE,
    MarkFormatError,
    parse_line,
    parse_timecode,
)

# Below this, a span is indistinguishable from a click and is written as an
# instant instead, letting the parser apply its own default span.
MIN_SPAN_SECONDS = 1.0


def format_timecode(seconds: float) -> str:
    """Seconds -> `MM:SS`, or `H:MM:SS` once there is an hour to show.

    `parse_timecode` refuses a minutes or seconds field of 60 or more, so the
    hour form is a correctness requirement past 3600s, not a cosmetic choice.
    """
    if seconds < 0:
        raise ValueError(f"negative time: {seconds}")
    whole = int(round(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def clean_note(note: str) -> str:
    """Collapse a typed note into something that survives a line-based format.

    A note is free text from a person watching a video, so it arrives with
    newlines, tabs and the occasional leading dash. Each of those changes how
    the line parses rather than how it reads.
    """
    flat = " ".join(note.split())
    stripped = flat.lstrip("#-").strip()
    if not stripped:
        raise ValueError("a mark needs a note")
    return stripped


def format_mark(start: float, end: float, note: str) -> str:
    """One mark -> one line, as a range or an instant.

    A backwards span is refused rather than repaired. It only arises from a
    mistyped edit, and the obvious repairs — swapping the ends, or collapsing
    it to an instant — both invent a duration the person never watched. A mark
    with the wrong duration is undetectable downstream, so it stops here.
    """
    text = clean_note(note)
    span = end - start
    if span < 0:
        raise ValueError(
            f"mark ends before it starts: {format_timecode(start)}-"
            f"{format_timecode(end)} ({text!r})"
        )
    if span < MIN_SPAN_SECONDS:
        return f"{format_timecode(start)}   {text}"
    return f"{format_timecode(start)}-{format_timecode(end)}   {text}"


def format_marks(marks: list[dict]) -> list[str]:
    """Whole mark list -> lines, earliest first, each one parser-checked."""
    ordered = sorted(marks, key=lambda m: float(m["start"]))
    lines = [
        format_mark(float(m["start"]), float(m["end"]), m.get("note", ""))
        for m in ordered
    ]
    for line in lines:
        parse_line(line)  # raises MarkFormatError before anything is written
    return lines


def _slice_header_index(lines: list[str], start: float, end: float) -> int:
    """Index of the `# slice A-B` line for this slice, or -1 if absent."""
    for number, line in enumerate(lines):
        match = SLICE_RE.match(line.strip())
        if not match:
            continue
        try:
            header = tuple(parse_timecode(t) for t in match.groups())
        except MarkFormatError:
            continue
        if header == (start, end):
            return number
    return -1


def _block_end_index(lines: list[str], header: int) -> int:
    """Where this slice's block stops — the next slice header, or the end."""
    for number in range(header + 1, len(lines)):
        if SLICE_RE.match(lines[number].strip()):
            return number
    return len(lines)


def splice_slice_block(text: str, start: float, end: float,
                       mark_lines: list[str]) -> str:
    """Replace one slice's marks, leaving every other slice untouched.

    Comments inside the block are kept: they are the only thing in the file a
    person wrote for themselves, and silently eating a note like "check this
    bit again" would be the tool overwriting the user's own words.
    """
    lines = text.splitlines()
    header = _slice_header_index(lines, start, end)
    if header < 0:
        raise ValueError(
            f"no '# slice' header for {format_timecode(start)}-"
            f"{format_timecode(end)} in the marks file"
        )
    stop = _block_end_index(lines, header)
    kept_comments = [
        line for line in lines[header + 1:stop] if line.strip().startswith("#")
    ]
    block = [lines[header], *mark_lines, *kept_comments, ""]
    return "\n".join([*lines[:header], *block, *lines[stop:]]).rstrip("\n") + "\n"


def write_slice_marks(path: str | Path, start: float, end: float,
                      marks: list[dict]) -> dict:
    """Write one slice's marks to the marks file, keeping a backup.

    The backup is not ceremony: this is the only copy of an hour of somebody's
    attention, and the write replaces a whole block of it.
    """
    target = Path(path)
    original = target.read_text()
    lines = format_marks(marks)
    updated = splice_slice_block(original, start, end, lines)
    Path(f"{target}.bak").write_text(original)
    target.write_text(updated)
    return {"written": len(lines), "backup": f"{target.name}.bak"}
