"""Local vision backend using an OpenAI-compatible chat/completions endpoint."""

from __future__ import annotations

import base64

import httpx

from podmetrix.backends.base import BackendError, build_scoring_prompt, parse_interest


class LocalBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        client=None,
        temperature: float | None = None,
        seed: int | None = None,
        extra_body: dict | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        # left unset by default (server's own default applies); the benchmark
        # pins them so a gate number is reproducible rather than one sample
        # from a temperature-1.0 distribution
        self.temperature = temperature
        self.seed = seed
        # server-specific payload keys, e.g. vLLM's
        # {"chat_template_kwargs": {"enable_thinking": False}} — a reasoning
        # model narrates its thinking straight into `content` otherwise, and
        # the JSON parser has no way to tell prose from reply
        self.extra_body = extra_body or {}
        self._client = client or httpx.Client(timeout=120)

    def score(self, frames: list[bytes], transcript: str, criteria: str = "") -> float:
        image_content = []
        for frame in frames:
            b64 = base64.b64encode(frame).decode()
            image_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                    },
                }
            )

        system, user_text = build_scoring_prompt(transcript, criteria)
        user_content = image_content + [{"type": "text", "text": user_text}]

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 50,
        }
        payload.update(self._sampling())

        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"local vision request failed: {exc}") from exc

        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return parse_interest(content)

    def _sampling(self) -> dict:
        """Sampling knobs to send, empty when the caller pinned nothing."""
        knobs = dict(self.extra_body)
        if self.temperature is not None:
            knobs["temperature"] = self.temperature
        if self.seed is not None:
            knobs["seed"] = self.seed
        return knobs

    def chat_vision(self, content: list[dict], max_tokens: int = 500) -> str:
        """Multimodal completion returning raw text.

        `score` also sends images but parses a single interest number out of
        the reply; this is for callers that want the model's words back —
        a bookmark decision plus its explanation, for instance. *content* is
        an already-built OpenAI content list (image_url and text parts).
        """
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
        }
        payload.update(self._sampling())
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"local vision chat failed: {exc}") from exc
        return resp.json()["choices"][0]["message"]["content"]

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        """Single text completion — transport for the transcript engine."""
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        payload.update(self._sampling())
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"local text request failed: {exc}") from exc
        return resp.json()["choices"][0]["message"]["content"]
