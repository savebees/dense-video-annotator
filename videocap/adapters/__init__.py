"""Shared OpenAI-compatible client used by the VLM and LLM adapters."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from openai import OpenAI

from videocap.config import ModelConfig

T = TypeVar("T")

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
        max_tokens: int,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=list(messages),  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=0,
            extra_body=self.extra_body or None,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("model returned an empty response")
        return content.strip()

    def complete_parsed(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        parse: Callable[[str], T],
    ) -> T:
        """Complete a chat and feed validation errors back to the model on retry."""

        conversation = list(messages)
        for attempt in range(self.max_parse_retries + 1):
            text = self.complete(conversation, max_tokens=max_tokens)
            try:
                return parse(text)
            except ValueError as exc:
                if attempt == self.max_parse_retries:
                    raise ValueError(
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


__all__ = ["ChatClient"]
