import json
from types import SimpleNamespace

import pytest

from videocap.adapters import (
    ChatClient,
    EmptyResponseError,
    ResponseParseError,
    ResponseTruncatedError,
)


def _response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
        ]
    )


def _client(responses, configured=None):
    client = ChatClient.__new__(ChatClient)
    client.model = "m"
    client.extra_body = {}
    client.max_tokens = configured
    client.max_parse_retries = 2
    client.requests = []
    remaining = list(responses)

    def create(**kwargs):
        client.requests.append(kwargs)
        return remaining.pop(0)

    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client


def test_reasoning_model_empty_content_from_length_truncation_is_a_clear_error():
    client = _client([_response(None, "length")], configured=1200)

    with pytest.raises(ResponseTruncatedError, match="max_tokens=1200") as info:
        client.complete([{"role": "user", "content": "hi"}])

    message = str(info.value)
    assert "finish_reason=length" in message
    assert "empty response" in message
    assert "hidden reasoning tokens" in message
    assert len(client.requests) == 1


def test_truncation_with_provider_default_points_at_setting_max_tokens():
    client = _client([_response("", "length")], configured=None)

    with pytest.raises(ResponseTruncatedError, match="provider's default output limit"):
        client.complete([{"role": "user", "content": "hi"}])


def test_empty_stop_response_reports_finish_reason():
    client = _client([_response("   ", "stop")])

    with pytest.raises(EmptyResponseError, match="finish_reason=stop"):
        client.complete([{"role": "user", "content": "hi"}])


def test_response_without_choices_is_a_clear_empty_error():
    client = _client([SimpleNamespace(choices=[])])

    with pytest.raises(EmptyResponseError, match="no choices"):
        client.complete([{"role": "user", "content": "hi"}])


def test_truncated_non_empty_text_is_returned_to_the_parser():
    # Only an empty truncated reply is turned into a provider error here; partial text
    # must still reach the parser so callers can report their own structural failure.
    client = _client([_response("half an answer", "length")])
    assert client.complete([{"role": "user", "content": "hi"}]) == "half an answer"


def test_truncated_completion_is_not_retried_by_complete_parsed():
    client = _client(
        [
            _response('{"verdict": "supported", "reason": "half', "length"),
            _response(json.dumps({"verdict": "supported", "reason": "ok"}), "stop"),
        ],
        configured=900,
    )

    def parse(text):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ResponseParseError(f"not valid JSON ({exc.msg})") from exc

    with pytest.raises(ResponseParseError, match="finish_reason=length: the reply was cut off"):
        client.complete_parsed([{"role": "user", "content": "hi"}], parse=parse)
    assert len(client.requests) == 1

    # A structural parse error without a length-truncated reply is still retried.
    client = _client(
        [
            _response("not json", "stop"),
            _response(json.dumps({"verdict": "supported", "reason": "ok"}), "stop"),
        ]
    )
    assert (
        client.complete_parsed([{"role": "user", "content": "hi"}], parse=parse)["verdict"]
        == "supported"
    )
    assert len(client.requests) == 2


def test_truncated_empty_completion_raises_before_parsing_and_is_not_retried():
    client = _client([_response("", "length"), _response("unused", "stop")], configured=500)

    with pytest.raises(ResponseTruncatedError, match="max_tokens=500"):
        client.complete_parsed([{"role": "user", "content": "hi"}], parse=lambda text: text)
    assert len(client.requests) == 1
