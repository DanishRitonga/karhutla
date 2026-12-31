from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib import error, request


logger = logging.getLogger("karhutla.gemini")

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_CHAT_MODEL = "gemini-3-flash-preview"


@dataclass
class GeminiClient:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    timeout: int = 60

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url=url,
            data=body,
            method="POST",
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
        )

        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                response_body = response.read().decode("utf-8")
                return json.loads(response_body)
        except error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")
            if len(err_text) > 600:
                err_text = f"{err_text[:600]}..."
            raise RuntimeError(
                f"Gemini API error ({exc.code}) on {endpoint}: {err_text}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(f"Failed to connect to Gemini API: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError("Gemini API request timed out") from exc

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_CHAT_MODEL,
        temperature: float = 0.1,
        thinking_level: str = "low",
    ) -> str:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            text = message.get("content", "")
            if role == "system":
                system_parts.append(text)
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": text}],
                }
            )

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }

        generation_config: dict[str, Any] = {"temperature": temperature}
        if thinking_level:
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        payload["generationConfig"] = generation_config

        model_path = model if model.startswith("models/") else f"models/{model}"
        for attempt in range(2):
            try:
                data = self._post(f"{model_path}:generateContent", payload)
                break
            except RuntimeError as exc:
                message = str(exc)
                transient = any(
                    f"Gemini API error ({code})" in message
                    for code in ("500", "502", "503", "504")
                ) or "Failed to connect to Gemini API" in message
                if attempt == 0 and transient:
                    logger.warning("Gemini transient error, retrying once: %s", message[:160])
                    time.sleep(1.5)
                    continue
                raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            answer = "".join(
                part.get("text", "") for part in parts if not part.get("thought")
            ).strip()
            if not answer:
                raise KeyError("empty answer")
            return answer
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Unexpected Gemini generateContent response format."
            ) from exc
