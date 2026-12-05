"""Hand-marked events: the only ground truth that can catch a lie.

Editor raw+edit pairs measure whether a *ranking* agrees with one editor's
taste. They cannot tell you whether the index claimed something that never
happened, or stayed silent while something did — the two failures that send a
creator back to rewatching the footage, which is the product's death.

So the truth is a human watching the material and writing down what occurs.
That is expensive, so it is spent on a few slices rather than a whole VOD, and
the slices are declared explicitly: recall can only be scored inside a stretch
someone actually watched. An index entry outside every slice is unjudged, not
wrong.

Marks live in a plain text file written while scrubbing, because an hour of
marking through an `input()` prompt is an hour with no way to go back and fix
a typo:

    # slice 20:00-30:00
    22:14-22:20   caught a fish
    22:40-24:10   walking, nothing
    25:03-25:22   died to a stalker, screamed

    # slice 1:45:00-1:55:00
    1:46:02       masayoshi jokes about the tank

Rules the format enforces:

* Times are `H:MM:SS`, `MM:SS` or plain seconds. A bare instant is allowed and
  gets a default span, because "she said fish at 22:14" is a real mark and
  demanding an end time for it invites made-up precision.
* Dull stretches are marked too. "walking, nothing" is a claim the index also
  makes, and one we have to be able to check.
* Marks outside any declared slice are a mistake worth reporting: it means the
  slice header is wrong, and the recall denominator would be silently off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MARK_SECONDS = 10.0
SLICE_RE = re.compile(r"^#\s*slice\s+(\S+)\s*-\s*(\S+)\s*$", re.IGNORECASE)
RANGE_RE = re.compile(r"^(\S+)\s*-\s*(\S+)\s+(.*\S)\s*$")
INSTANT_RE = re.compile(r"^(\S+)\s+(.*\S)\s*$")


class MarkFormatError(ValueError):
    """A line that cannot be read as a slice header, a mark, or a comment."""


@dataclass(frozen=True)
class Mark:
    start: float
    end: float
    note: str


@dataclass(frozen=True)
class Slice:
    start: float
    end: float

    def contains(self, mark: Mark) -> bool:
        """Overlap, not containment — a mark may straddle the slice edge."""
        return mark.end > self.start and mark.start < self.end


@dataclass(frozen=True)
class MarkFile:
    slices: tuple[Slice, ...]
    marks: tuple[Mark, ...]

    @property
    def marked_seconds(self) -> float:
        return sum(s.end - s.start for s in self.slices)

    def orphans(self) -> tuple[Mark, ...]:
        """Marks landing outside every declared slice."""
        return tuple(
            m for m in self.marks if not any(s.contains(m) for s in self.slices)
        )


def parse_timecode(text: str) -> float:
    """`1:45:30`, `22:14` or `1334` -> seconds.

    Raises `MarkFormatError` rather than guessing: a mistyped timecode that
    silently parses puts a mark in the wrong place, and every number derived
    from it is then wrong in a way nothing downstream can detect.
    """
    parts = text.split(":")
    if len(parts) > 3:
        raise MarkFormatError(f"not a timecode: {text!r}")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise MarkFormatError(f"not a timecode: {text!r}") from None
    if any(n < 0 for n in numbers):
        raise MarkFormatError(f"negative time: {text!r}")
    if len(numbers) > 1 and any(n >= 60 for n in numbers[1:]):
        raise MarkFormatError(f"minutes/seconds must be under 60: {text!r}")
    seconds = 0.0
    for n in numbers:
        seconds = seconds * 60 + n
    return seconds


def parse_line(line: str, default_span: float = DEFAULT_MARK_SECONDS):
    """One line -> a `Slice`, a `Mark`, or None for blanks and comments."""
    stripped = line.strip()
    if not stripped:
        return None
    slice_match = SLICE_RE.match(stripped)
    if slice_match:
        start, end = (parse_timecode(t) for t in slice_match.groups())
        if end <= start:
            raise MarkFormatError(f"slice ends before it starts: {stripped!r}")
        return Slice(start, end)
    if stripped.startswith("#"):
        return None
    return _parse_mark(stripped, default_span)


def _parse_mark(text: str, default_span: float) -> Mark:
    """`START-END note` or `AT note` -> Mark."""
    range_match = RANGE_RE.match(text)
    if range_match:
        start, end = (parse_timecode(t) for t in range_match.groups()[:2])
        if end <= start:
            raise MarkFormatError(f"mark ends before it starts: {text!r}")
        return Mark(start, end, range_match.group(3))
    instant_match = INSTANT_RE.match(text)
    if instant_match:
        at = parse_timecode(instant_match.group(1))
        return Mark(at, at + default_span, instant_match.group(2))
    raise MarkFormatError(f"want 'START-END note' or 'AT note', got {text!r}")


def load_marks(path: str | Path, default_span: float = DEFAULT_MARK_SECONDS) -> MarkFile:
    """Read a marks file, reporting the line number of the first bad line."""
    slices: list[Slice] = []
    marks: list[Mark] = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        try:
            parsed = parse_line(line, default_span)
        except MarkFormatError as exc:
            raise MarkFormatError(f"line {number}: {exc}") from None
        if isinstance(parsed, Slice):
            slices.append(parsed)
        elif isinstance(parsed, Mark):
            marks.append(parsed)
    return MarkFile(tuple(slices), tuple(sorted(marks, key=lambda m: m.start)))
