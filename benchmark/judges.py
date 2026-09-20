"""Judge backends for the taste probes — local vLLM or a cloud model.

The probes ask one question the local runs cannot answer alone: is the wall
"this 27B judge is too small" or "the transcript does not carry the signal"?
That needs other judges on the identical prompts, so the only thing that
changes between arms is the model.

Gemini and Mistral both speak OpenAI-compatible endpoints, so `LocalBackend`
is the whole transport; only base URL, key source and sampling knobs differ.

Key handling: cloud keys are read from the environment ONLY, never from
argv. A key on a command line leaks into shell history, `ps`, and any log
that captures the invocation; the local box's own token does not leave the
LAN, a vendor key does. Nothing here prints or serializes a key, and no key
is ever written into an artifact, a cache file or an error message.

Egress note: choosing a cloud judge sends transcript text off this box. For
this benchmark that text is a public YouTube VOD, but the choice is explicit
and per-run — no default sends anything outward.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from podmetrix.backends.base import BackendError
from podmetrix.backends.local import LocalBackend

CACHE_DIR = Path(__file__).resolve().parent / ".cache"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_KEY_ENV = "GEMINI_API_KEY"

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_KEY_ENV = "MISTRAL_API_KEY"

# Kinds served on this box over an OpenAI-compatible endpoint. One model is
# loaded at a time (`llmw use <repo>`), so the base URL is shared and the kind
# says which weights are expected to answer on it.
LOCAL_KINDS = ("local", "deepseek")

DEFAULT_MODELS = {
    "local": "Qwen/Qwen3.6-27B",
    # llama.cpp serves a single model and ignores the `model` field, so this
    # string is not a routing key — it is what lands in the run manifest.
    # Keep it the real weights, or a result becomes unattributable.
    "deepseek": "YTan2000/R2-DeepSeek-V4-Flash-0731-TQ3_4S",
    # Not a pro model on purpose: pro tiers answer 429 (zero quota) on a free
    # key, and a judge that cannot run is not a judge. Flash-class still
    # changes vendor, training data and taste, which is what the arm tests —
    # but see FINDINGS: it is NOT the "is 27B too small" capability test.
    "gemini": "gemini-3-flash-preview",
    # Verified against the account's model list at run time — see
    # `list_models`; a stale default is a 404, not a silent substitution.
    "mistral": "mistral-large-latest",
}


def _require_key(env_var: str) -> str:
    """Cloud key from the environment, or a refusal that names the variable.

    The message deliberately carries the variable name and nothing else — an
    error that echoed the value would land the key in logs and transcripts,
    which is exactly the failure this indirection exists to prevent.
    """
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(
            f"{env_var} is not set — export it in the shell that runs the "
            "probe (do not pass it as a command-line argument, and do not "
            "paste it into a chat or a commit)"
        )
    return key


class RetryingBackend:
    """Backoff wrapper — free-tier judges rate-limit mid-probe.

    A probe is 42-84 calls; losing run 30 to a 429 wastes the whole arm and,
    worse, silently turns a rate limit into an "unparseable" verdict that
    reads as model behaviour. Retries only on rate limiting; every other
    error propagates untouched.
    """

    def __init__(self, inner, attempts: int = 6, base_delay: float = 4.0):
        self._inner = inner
        self._attempts = attempts
        self._base_delay = base_delay

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        for attempt in range(self._attempts):
            try:
                return self._inner.chat_text(prompt, max_tokens=max_tokens)
            except BackendError as exc:
                if "429" not in str(exc) or attempt == self._attempts - 1:
                    raise
                time.sleep(self._base_delay * (2**attempt))
        raise AssertionError("unreachable")


class CachedBackend:
    """Reply cache keyed by prompt — a free-tier day's quota is finite.

    A probe arm that dies on call 18 of 42 must not have to re-buy the first
    17 answers to finish. Every judge runs at temperature 0, so a repeated
    prompt is meant to be the same answer anyway; caching makes a resumed run
    identical to an uninterrupted one instead of a fresh sample.

    Keyed on model label + prompt, so arms never read each other's replies.
    """

    def __init__(self, inner, path: Path):
        self._inner = inner
        self._path = path
        self._store: dict[str, str] = {}
        if path.exists():
            self._store = json.loads(path.read_text())

    @property
    def hits(self) -> int:
        return len(self._store)

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        key = hashlib.sha1(prompt.encode()).hexdigest()
        if key in self._store:
            return self._store[key]
        reply = self._inner.chat_text(prompt, max_tokens=max_tokens)
        self._store[key] = reply
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._store))
        return reply


def _local_judge(model: str, base_url: str, api_key: str | None) -> LocalBackend:
    """A model served on the box. Thinking off, or the reply is prose, not JSON.

    Both servers honour `chat_template_kwargs`: vLLM applies it to Qwen's
    template, llama.cpp to DeepSeek's. Where they differ is what a thinking
    model does when it is left on — vLLM writes the thoughts into `content`
    (which is why this knob exists), llama.cpp splits them into
    `reasoning_content`. Sending it in both cases keeps one code path.
    """
    return LocalBackend(
        base_url,
        model,
        api_key,
        temperature=0.0,
        seed=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def _gemini_judge(model: str) -> RetryingBackend:
    """Gemini via its OpenAI-compatible endpoint, key from the environment.

    `seed` is left unset: it is not part of Gemini's compatibility surface,
    and sending unknown sampling keys is a 400, not a silent ignore.

    `reasoning_effort: none` is the parity knob. The local judge runs with
    Qwen's thinking disabled; a Gemini 3 model left to think spends the token
    budget on thoughts and returns empty content, which would compare a
    thinking judge against a non-thinking one and call the difference taste.
    """
    key = _require_key(GEMINI_KEY_ENV)
    inner = LocalBackend(
        GEMINI_BASE_URL,
        model,
        key,
        temperature=0.0,
        extra_body={"reasoning_effort": "none"},
    )
    return RetryingBackend(inner)


def _mistral_judge(model: str) -> RetryingBackend:
    """Mistral via La Plateforme's OpenAI-compatible endpoint.

    `seed` is spelled `random_seed` here, so the pinning goes in extra_body
    rather than through `LocalBackend`'s `seed=`, which would send the
    OpenAI name and get rejected.
    """
    key = _require_key(MISTRAL_KEY_ENV)
    inner = LocalBackend(
        MISTRAL_BASE_URL,
        model,
        key,
        temperature=0.0,
        extra_body={"random_seed": 0},
    )
    return RetryingBackend(inner)


def list_models(kind: str) -> list[str]:
    """Model ids the key can actually see — pin from this, never from memory."""
    import httpx

    base, env = {
        "gemini": (GEMINI_BASE_URL, GEMINI_KEY_ENV),
        "mistral": (MISTRAL_BASE_URL, MISTRAL_KEY_ENV),
    }[kind]
    resp = httpx.get(
        f"{base}/models",
        headers={"Authorization": f"Bearer {_require_key(env)}"},
        timeout=30,
    )
    resp.raise_for_status()
    return sorted(m["id"] for m in resp.json()["data"])


def build_judge(
    kind: str,
    model: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str | None = None,
):
    """One judge, selected by *kind* — everything else about the probe is fixed."""
    name = model or DEFAULT_MODELS.get(kind, "")
    if kind in LOCAL_KINDS:
        return _local_judge(name, base_url, api_key)
    cloud = {"gemini": _gemini_judge, "mistral": _mistral_judge}.get(kind)
    if cloud:
        label = judge_label(kind, name)
        return CachedBackend(cloud(name), CACHE_DIR / f"verdicts-{label}.json")
    raise ValueError(
        f"unknown judge: {kind!r} (expected "
        f"{' | '.join((*LOCAL_KINDS, 'gemini', 'mistral'))})"
    )


def judge_label(kind: str, model: str | None) -> str:
    """Stable name for output files, so arms never overwrite each other."""
    return f"{kind}-{(model or DEFAULT_MODELS.get(kind, 'unknown')).split('/')[-1]}"
