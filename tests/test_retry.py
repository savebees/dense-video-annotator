import pytest

from videocap.adapters import ChatClient
from videocap.adapters.llm import parse_dimensions
from videocap.structured import DIMENSIONS

VALID_CAPTIONS = "\n".join(f"[{name}]\n{name} caption" for name in DIMENSIONS)


def _client(responses, max_parse_retries=2):
    client = ChatClient.__new__(ChatClient)
    client.max_parse_retries = max_parse_retries
    seen = []

    def complete(messages, *, max_tokens):
        seen.append(messages)
        return responses.pop(0)

    client.complete = complete
    return client, seen


def test_parse_retry_sends_validation_feedback_and_returns_parsed_result():
    client, seen = _client(["not the expected format", VALID_CAPTIONS])

    result = client.complete_parsed(
        [{"role": "user", "content": "describe"}],
        max_tokens=100,
        parse=parse_dimensions,
    )

    assert tuple(result) == DIMENSIONS
    assert len(seen) == 2
    assert seen[1][-2] == {"role": "assistant", "content": "not the expected format"}
    assert seen[1][-1]["role"] == "user"
    assert "could not be parsed" in seen[1][-1]["content"]


def test_parse_retry_raises_after_exhausting_attempts():
    client, seen = _client(["bad", "bad", "bad"], max_parse_retries=2)

    with pytest.raises(ValueError, match="after 3 attempts"):
        client.complete_parsed(
            [{"role": "user", "content": "describe"}],
            max_tokens=100,
            parse=parse_dimensions,
        )

    assert len(seen) == 3


def test_parse_retry_can_be_disabled():
    client, seen = _client(["bad", VALID_CAPTIONS], max_parse_retries=0)

    with pytest.raises(ValueError, match="after 1 attempts"):
        client.complete_parsed(
            [{"role": "user", "content": "describe"}],
            max_tokens=100,
            parse=parse_dimensions,
        )

    assert len(seen) == 1


def test_content_quality_errors_are_not_retried_by_the_adapter():
    client, seen = _client(["first reply", "second reply"])

    def parse(text):
        raise ValueError("answer is weakly grounded")

    with pytest.raises(ValueError, match="weakly grounded"):
        client.complete_parsed(
            [{"role": "user", "content": "describe"}],
            max_tokens=100,
            parse=parse,
        )

    assert len(seen) == 1
