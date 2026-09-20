"""Harness plumbing: know your model, know your truth, know your run.

Three failures cost real time in this project, and none of them were modelling
problems:

  * **Silent capability mismatch.** A backend that cannot take images, or
    narrates its thinking into `content`, or rejects `seed`, produces a run
    that looks finished and means nothing. Probe first, once, cheaply.
  * **Degenerate ground truth.** One title's marks covered 68% of every tile,
    so "precision 79%" was a ×1.17 lift over a coin flip. A truth set has to
    be checked before results computed from it are believed.
  * **Unattributable artifacts.** Result files drifted from the runs that
    produced them, so numbers could not be traced to a model, a prompt or a
    commit. Every artifact should carry its own provenance.

Nothing here judges video. It is the scaffolding that makes the judging
comparable across models, which is the point of a harness.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field


@dataclass
class Capabilities:
    """What a backend can actually do, established by asking it."""

    json_object: bool = False
    vision: bool = False
    deterministic: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def usable_for_full_flow(self) -> bool:
        return self.json_object and self.vision


TINY_JPEG = bytes.fromhex(
    # A real 8x8 grey JPEG from ffmpeg. The first version of this literal was
    # hand-written and not decodable, so the probe reported "no vision" for a
    # backend that has it — a false negative in the one tool whose job is
    # telling the truth about a backend.
    "ffd8ffe000104a46494600010200000100010000fffe00104c61766336302e33312e3130"
    "3200ffdb0043000828282f282f373737373737413c414343434141414143434348484855"
    "555548484843434848505055555c5f5c575755575f5f646464787873738c8c91acaccfff"
    "c4004a000100000000000000000000000000000000010100000000000000000000000000"
    "000000100100000000000000000000000000000000110100000000000000000000000000"
    "000000ffc00011080008000803012200021100031100ffda000c03010002110311003f00"
    "000fffd9"
)



def probe_backend(backend) -> Capabilities:
    """Ask a backend what it supports, instead of assuming.

    Determinism is checked by asking the same question twice: a backend that
    answers differently at temperature 0 cannot support a gate, and this
    project has one (vLLM batch ordering) that does exactly that. It is a
    warning, not a failure — you can still measure, you just cannot promise
    the number is reproducible.
    """
    import base64

    caps = Capabilities()

    try:
        first = backend.chat_text('Reply with ONLY this JSON: {"ok": 1}', max_tokens=40)
        json.loads(first[first.index("{"): first.rindex("}") + 1])
        caps.json_object = True
    except Exception as exc:  # noqa: BLE001 - probing, any failure is an answer
        caps.notes.append(f"json: {type(exc).__name__}")
        return caps

    try:
        second = backend.chat_text('Reply with ONLY this JSON: {"ok": 1}', max_tokens=40)
        caps.deterministic = first.strip() == second.strip()
        if not caps.deterministic:
            caps.notes.append("same prompt gave two answers at temperature 0")
    except Exception as exc:  # noqa: BLE001
        caps.notes.append(f"determinism probe failed: {type(exc).__name__}")

    if not hasattr(backend, "chat_vision"):
        caps.notes.append("backend has no chat_vision")
        return caps
    try:
        url = f"data:image/jpeg;base64,{base64.b64encode(TINY_JPEG).decode()}"
        backend.chat_vision(
            [{"type": "image_url", "image_url": {"url": url}},
             {"type": "text", "text": "Reply with ONLY this JSON: {\"ok\": 1}"}],
            max_tokens=40,
        )
        caps.vision = True
    except Exception as exc:  # noqa: BLE001
        caps.notes.append(f"vision: {type(exc).__name__}")
    return caps


def truth_health(marks: list[dict], duration: float, tile: float = 90.0) -> dict:
    """Is this truth set discriminating, or does it cover everything?

    `base_rate` is the share of uniform tiles that touch any mark — what a
    method scores by doing nothing. Above ~0.5 the truth set cannot separate a
    good picker from a bad one, and every precision figure derived from it is
    close to meaningless.
    """
    covered = sum(m["end"] - m["start"] for m in marks)
    tiles = max(int(duration // tile), 1)
    touched = sum(
        1
        for i in range(tiles)
        if any(m["end"] > i * tile and m["start"] < (i + 1) * tile for m in marks)
    )
    base_rate = touched / tiles
    return {
        "marks": len(marks),
        "timeline_covered": round(covered / duration, 3),
        "base_rate": round(base_rate, 3),
        "verdict": (
            "DEGENERATE — marks cover most of the timeline; precision is "
            "uninformative here"
            if base_rate > 0.5
            else "usable"
        ),
    }


def git_sha() -> str:
    """Short commit of the working tree, or a marker when there isn't one."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def prompt_fingerprint(text: str) -> str:
    """Short hash of a prompt, so a result can be tied to the wording that made it."""
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def run_manifest(*, model: str, backend: str, profile: str, prompt: str,
                 capabilities: Capabilities, extra: dict | None = None) -> dict:
    """Everything needed to say what produced a number.

    Written beside every artifact. A result whose model, prompt wording and
    code version cannot be recovered is an anecdote.
    """
    return {
        "model": model,
        "backend": backend,
        "profile": profile,
        "prompt_sha": prompt_fingerprint(prompt),
        "git": git_sha(),
        "capabilities": asdict(capabilities),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **(extra or {}),
    }
