"""Shared OpenAI-compatible client used by the VLM and LLM adapters."""

from __future__ import annotations

import time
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


class ResponseTruncatedError(RuntimeError):
    """The provider stopped the completion at the output-token limit.

    This usually means ``max_tokens`` is too small for the model, especially for
    reasoning models that spend budget before emitting visible content.
    """


class EmptyResponseError(RuntimeError):
    """The model returned no visible content."""


class ModelRequestError(RuntimeError):
    """A provider refused the request; the message names the env var and likely cause."""


def _friendly_provider_error(
    exc: Exception, *, model: str, base_url: str, api_key_env: str, role: str
) -> Exception:
    """Translate 401/403/404 provider errors into actionable messages for the user."""

    from openai import AuthenticationError, NotFoundError, PermissionDeniedError

    status = getattr(exc, "status_code", None)
    if status not in {401, 403, 404} and not isinstance(
        exc, (AuthenticationError, PermissionDeniedError, NotFoundError)
    ):
        return exc
    hint: list[str] = []
    if status == 401 or isinstance(exc, AuthenticationError):
        hint.append(
            f"{api_key_env} was rejected by the endpoint {base_url} (HTTP 401). "
            "Check that the key is valid/not expired and belongs to this provider."
        )
    elif status == 403 or isinstance(exc, PermissionDeniedError):
        hint.append(
            f"{api_key_env} is not allowed to call {base_url} (HTTP 403): check quota/permissions."
        )
    elif status == 404 or isinstance(exc, NotFoundError):
        hint.append(
            f"{base_url} answered HTTP 404 for model {model!r}: check base_url and model id "
            f"for this provider (or that the model is enabled for {api_key_env})."
        )
    hint.append(f"role={role} model={model!r} key_env={api_key_env} base_url={base_url}")
    return ModelRequestError(" ".join(hint))


_PARSE_RETRY_MESSAGE = (
    "Your previous response could not be parsed: {error}\n"
    "Return a corrected response that follows the requested format exactly, "
    "with no extra commentary."
)


class ChatClient:
    def __init__(self, config: ModelConfig) -> None:
        from videocap.providers import is_local_model, resolve_api_key

        api_key = resolve_api_key(config.api_key_env, local=is_local_model(config))
        self.model = config.model
        self.base_url = config.base_url
        self.api_key_env = config.api_key_env
        self.role = "llm" if type(config).__name__ == "ModelConfig" else "vlm"
        self.extra_body = dict(config.extra_body)
        self.max_parse_retries = config.max_parse_retries
        self.max_tokens = config.max_tokens
        self.request_interval_sec = config.request_interval_sec
        self._last_request_at: float | None = None
        self.last_finish_reason: str | None = None
        self.client = OpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout_sec,
            max_retries=config.max_retries,
        )

    def _pace(self) -> None:
        """Sleep so consecutive requests are at least ``request_interval_sec`` apart."""

        interval = float(getattr(self, "request_interval_sec", 0.0) or 0.0)
        if interval <= 0:
            return
        last = getattr(self, "_last_request_at", None)
        if last is not None:
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_request_at = time.monotonic()

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat completion, using ``max_tokens`` over the configured default."""

        pace = getattr(self, "_pace", None)
        if callable(pace):
            pace()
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
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            raise _friendly_provider_error(
                exc,
                model=self.model,
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                role=self.role,
            ) from exc
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise EmptyResponseError(
                "model returned no choices; check that the configured model answered the request"
            )
        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        self.last_finish_reason = finish_reason
        content = choice.message.content
        if finish_reason == "length":
            limit = (
                f"max_tokens={effective_max_tokens}"
                if effective_max_tokens is not None
                else "the provider's default output limit (set max_tokens explicitly)"
            )
            if not content or not content.strip():
                raise ResponseTruncatedError(
                    "model returned an empty response because it hit the output-token limit "
                    f"({limit}, finish_reason=length). Increase max_tokens for this model, "
                    "especially if it uses hidden reasoning tokens."
                )
        if not content or not content.strip():
            raise EmptyResponseError(
                "model returned an empty response"
                + (f" (finish_reason={finish_reason})" if finish_reason else "")
            )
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
        raised immediately so callers can decide what to keep. Provider errors from
        :meth:`complete` (empty responses, token-limit truncation, transport errors) are
        never retried here.
        """

        conversation = list(messages)
        for attempt in range(self.max_parse_retries + 1):
            text = self.complete(conversation, max_tokens=max_tokens)
            try:
                return parse(text)
            except ResponseParseError as exc:
                if getattr(self, "last_finish_reason", None) == "length":
                    # Retrying a reply cut off by the output limit just burns budget again.
                    effective = max_tokens if max_tokens is not None else self.max_tokens
                    limit = f"max_tokens={effective}" if effective is not None else "max_tokens"
                    raise ResponseParseError(
                        f"{exc} (finish_reason=length: the reply was cut off at {limit}; "
                        "increase max_tokens for this model)"
                    ) from exc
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


__all__ = [
    "ChatClient",
    "EmptyResponseError",
    "ModelRequestError",
    "ResponseParseError",
    "ResponseTruncatedError",
]
