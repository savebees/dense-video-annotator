"""Shared OpenAI-compatible client used by the VLM and LLM adapters."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from openai import OpenAI

from videocap.config import ModelConfig

T = TypeVar("T")


class ResponseParseError(ValueError):
    """A model reply could not be turned into the requested shape.

    This is structural: the reply is missing fields, is not valid JSON, or names
    something outside the supplied input. Callers may raise a plain ``ValueError``
    from a parser for content-quality issues, which are reported to the callers
    without asking the model again.
    """


_PARSE_RETRY_MESSAGE = (
    "Your previous response could not be parsed: {error}\n"
    "Return a corrected response that follows the requested format exactly, "
    "with no extra commentary."
)


class ChatClient:
    def __init__(self, config: ModelConfig) -> None:
        api_key = os.getenv(config.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key environment variable: {config.api_key_env}")
        self.model = config.model
        self.extra_body = dict(config.extra_body)
        self.max_parse_retries = config.max_parse_retries
        self.max_tokens = config.max_tokens
        self.client = OpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout_sec,
            max_retries=config.max_retries,
        )

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat completion, using ``max_tokens`` over the configured default."""

        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        request: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": 0,
        }
        if effective_max_tokens is not None:
            request["max_tokens"] = effective_max_tokens
        if self.extra_body:
            request["extra_body"] = self.extra_body
        response = self.client.chat.completions.create(**request)
        content = response.choices[0].message.content
        if not content:
            raise ValueError("model returned an empty response")
        return content.strip()

    def complete_parsed(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        parse: Callable[[str], T],
    ) -> T:
        """Complete a chat and feed structural errors back to the model on retry.

        Only :class:`ResponseParseError` triggers a retry with corrective feedback.
        Other exceptions from ``parse`` (for example content-quality rejections) are
        raised immediately so callers can decide what to keep.
        """

        conversation = list(messages)
        for attempt in range(self.max_parse_retries + 1):
            text = self.complete(conversation, max_tokens=max_tokens)
            try:
                return parse(text)
            except ResponseParseError as exc:
                if attempt == self.max_parse_retries:
                    raise ResponseParseError(
                        f"invalid model response after {attempt + 1} attempts: {exc}"
                    ) from exc
                conversation.extend(
                    (
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": _PARSE_RETRY_MESSAGE.format(error=exc),
                        },
                    )
                )
        raise AssertionError("unreachable")


__all__ = ["ChatClient", "ResponseParseError"]
