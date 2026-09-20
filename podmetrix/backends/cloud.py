"""Cloud vision backend for OpenAI and Gemini."""

from __future__ import annotations

import base64

import httpx

from podmetrix.backends.base import BackendError, build_scoring_prompt, parse_interest

_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _prompt_text(transcript: str, criteria: str) -> str:
    # Cloud providers get one text block: fold the system line into the user text.
    system, user = build_scoring_prompt(transcript, criteria)
    return f"{system}\n\n{user}"


class CloudBackend:
    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        client=None,
    ):
        self.provider = provider
        self.api_key = api_key
        self.model = model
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

        text = _prompt_text(transcript, criteria)
        if self.provider == "openai":
            return self._score_openai(image_content, text)
        elif self.provider == "gemini":
            return self._score_gemini(image_content, text)
        else:
            raise BackendError(f"unknown provider: {self.provider!r}")

    def _score_openai(
        self, image_content: list[dict], text: str
    ) -> float:
        user_content = image_content + [
            {
                "type": "text",
                "text": text,
            },
        ]

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": 50,
        }

        try:
            resp = self._client.post(
                _OPENAI_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            try:
                data = resp.json()
                msg = data.get("error", {}).get("message", str(exc))
            except Exception:
                msg = str(exc)
            raise BackendError(f"openai request failed: {msg}") from exc

        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return parse_interest(content)

    def _score_gemini(
        self, image_content: list[dict], text: str
    ) -> float:
        parts: list[dict] = [
            {"text": text},
        ]
        for img in image_content:
            b64 = img["image_url"]["url"].split(",", 1)[1]
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": b64,
                    },
                }
            )

        payload = {
            "contents": [{"parts": parts}],
        }

        url = _GEMINI_URL.format(model=self.model) + f"?key={self.api_key}"

        try:
            resp = self._client.post(url, json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            # Try to extract a readable error message from the response body
            try:
                data = resp.json()
                msg = data.get("error", {}).get("message", str(exc))
            except Exception:
                msg = str(exc)
            raise BackendError(f"gemini request failed: {msg}") from exc

        data = resp.json()
        content = data["candidates"][0]["content"]["parts"][0]["text"]
        return parse_interest(content)

    def chat_text(self, prompt: str, max_tokens: int = 2000) -> str:
        """Single text completion — transport for the transcript engine."""
        if self.provider == "openai":
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            }
            try:
                resp = self._client.post(
                    _OPENAI_URL,
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise BackendError(f"openai text request failed: {exc}") from exc
            return resp.json()["choices"][0]["message"]["content"]
        elif self.provider == "gemini":
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            url = _GEMINI_URL.format(model=self.model) + f"?key={self.api_key}"
            try:
                resp = self._client.post(url, json=payload)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise BackendError(f"gemini text request failed: {exc}") from exc
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        raise BackendError(f"unknown provider: {self.provider!r}")
