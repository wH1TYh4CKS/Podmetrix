"""Profiles: what counts as a moment, and how to go looking for it.

A profile is not a prompt. It is the whole recipe for one kind of content:

  * `peaks`    — how to tune candidate detection for this material
  * `bookmarks`— the categories an editor of this material wants back
  * `criteria` — the sentence handed to the model when it explains a moment

Bundling these matters because they are not independent. Gameplay moments are
loud and short, so the detector runs hot and the windows are tight; a talk
show's moments are neither, so the same settings would return 50 bookmarks of
someone laughing at their own joke.

Only the gaming profile's numbers are measured. The others are starting
points written down so they can be falsified — see `validated` on each.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PeakSettings:
    """Candidate-detection tuning for one kind of content.

    *quantile* is the loudness threshold as a fraction of this video's own
    distribution, never an absolute dB — broadcast audio is limited and every
    upload has a different gain.

    *lead* exceeds *tail* on purpose: the run-up is what makes a moment
    legible, while the payoff is usually the loud part itself.
    """

    quantile: float = 0.99
    lead: float = 15.0
    tail: float = 8.0
    min_seconds: float = 20.0
    max_seconds: float = 120.0
    merge_gap: float = 5.0


@dataclass(frozen=True)
class Profile:
    """One content type's full recipe.

    *visual_cues* and *verbal_cues* are the user's own tells. Streamers
    already signal their editors — a look at the camera, "clip that", a
    particular laugh — and those signals are worth more than any general
    notion of "interesting", because they encode what THIS creator thinks is
    clippable. They are the reason the pipeline looks at frames at all: a
    smile on a facecam is invisible to a transcript and silent to an RMS
    envelope.
    """

    name: str
    peaks: PeakSettings
    bookmarks: tuple[str, ...]
    criteria: str
    validated: str
    notes: str = ""
    visual_cues: tuple[str, ...] = ()
    verbal_cues: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict) -> "Profile":
        """Build a profile from user-supplied JSON.

        Everything except a name has a default, so a user can describe their
        content in one field ("bookmark whenever I laugh") and still get a
        working profile.
        """
        peaks = PeakSettings(**data.get("peaks", {}))
        return cls(
            name=data["name"],
            peaks=peaks,
            bookmarks=tuple(data.get("bookmarks", DEFAULT_BOOKMARKS)),
            criteria=data.get("criteria", ""),
            validated=data.get("validated", "user-defined — not validated"),
            notes=data.get("notes", ""),
            visual_cues=tuple(data.get("visual_cues", ())),
            verbal_cues=tuple(data.get("verbal_cues", ())),
        )

    def brief(self) -> str:
        """The profile rendered for the model: what to hunt, and by what tell.

        Cues are stated as evidence to look for rather than rules to obey —
        an instruction like "bookmark every smile" turns the pass into a
        smile detector and buries everything else the editor wanted.
        """
        parts = [f"What this editor wants to bookmark: {self.criteria}"]
        if self.visual_cues:
            parts.append(
                "Visual tells to watch for in the frames (this creator's own "
                "signals to their editor): "
                + "; ".join(self.visual_cues)
            )
        if self.verbal_cues:
            parts.append(
                "Spoken tells to watch for in the transcript: "
                + "; ".join(self.verbal_cues)
            )
        if self.visual_cues or self.verbal_cues:
            parts.append(
                "A tell is strong evidence, not a rule — a stretch showing one "
                "is usually worth bookmarking, and a genuinely good moment "
                "still counts without any."
            )
        return "\n".join(parts)


DEFAULT_BOOKMARKS = ("moment", "reaction", "story", "sponsor")


def load_profile(path) -> Profile:
    """Read a user-authored profile from a JSON file."""
    import json
    from pathlib import Path

    return Profile.from_dict(json.loads(Path(path).read_text()))


GAMING = Profile(
    name="gaming",
    # Measured on vod-a (3.7h Subnautica 2 VOD vs its real 16.6min edit):
    # this config put 53 bookmarks / 27.2 minutes in front of the editor and
    # covered 87.1% of the screen time their published video actually used.
    # Wider padding lost 20+ points at the same budget — long windows eat the
    # review budget faster than they add coverage.
    peaks=PeakSettings(quantile=0.99, lead=15.0, tail=8.0),
    bookmarks=("reaction", "fail", "clutch", "discovery", "banter", "sponsor"),
    criteria=(
        "Moments a gameplay editor would cut: big reactions, deaths and fails, "
        "clutch plays, discoveries, and funny exchanges between players."
    ),
    visual_cues=(
        "the streamer's facecam shows a big reaction — laughing, recoiling, "
        "hands to face, leaning into the camera",
        "the game view shows a death, respawn or failure screen",
        "something visually unusual or dramatic happens on screen",
    ),
    verbal_cues=(
        "shouting, screaming or sustained laughter",
        "says something like 'clip that', 'did you see that', 'oh my god'",
    ),
    validated="measured 2026-08-09 — audio arm ×1.90 vs random, n=1 title",
)

COOKING = Profile(
    name="cooking",
    # Loudness is a dead signal on this material (measured ×1.02 vs random on
    # a 175min cooking stream, 7.4 dB headroom), so the quantile is cool and
    # the real work is expected to come from the cues below.
    peaks=PeakSettings(quantile=0.97, lead=20.0, tail=12.0, min_seconds=30.0),
    bookmarks=("mishap", "reaction", "banter", "technique", "taste-test", "sponsor"),
    criteria=(
        "Moments a cooking-stream editor would cut: things going wrong, "
        "tasting and reacting to food, funny exchanges with chat or guests, "
        "and moments where the host is visibly delighted or disgusted."
    ),
    visual_cues=(
        "the host's face shows a strong reaction — delight, disgust, surprise",
        "something goes wrong on the counter: a spill, a burn, a mess",
        "a finished dish is presented or tasted on camera",
    ),
    verbal_cues=(
        "laughter, or an exclamation while tasting",
        "admitting a mistake, or reading chat out loud",
    ),
    validated="NOT VALIDATED — cue arm pending",
)

TALK = Profile(
    name="talk",
    # UNMEASURED. Conversational audio is compressed: the podcast sampled on
    # 2026-08-09 had 10.4 dB of headroom above its median versus 18.4 dB for
    # the gameplay VOD, so a hot threshold would return almost nothing and a
    # cool one would return everything. Wider windows because a point in a
    # conversation takes longer to make than a scream takes to scream.
    peaks=PeakSettings(quantile=0.95, lead=25.0, tail=15.0, min_seconds=30.0),
    bookmarks=("story", "argument", "revelation", "joke", "tangent", "sponsor"),
    criteria=(
        "Moments a talk-show editor would cut: strong stories, disagreements, "
        "revelations, jokes that land, and memorable tangents."
    ),
    validated="NOT VALIDATED — no usable raw+edit pair found yet",
    notes=(
        "Loudness alone is the wrong primary signal here and tuning cannot fix "
        "that: a calm revelation is the moment, and it is quiet. This profile "
        "needs a second signal (laughter, pause-before-line, speech-rate "
        "change, interruption) before its numbers mean anything."
    ),
)

PROFILES = {p.name: p for p in (GAMING, COOKING, TALK)}
DEFAULT_PROFILE = GAMING


def get_profile(name: str | None) -> Profile:
    """Profile by name, falling back to the only measured one."""
    if not name:
        return DEFAULT_PROFILE
    return PROFILES.get(name, DEFAULT_PROFILE)
