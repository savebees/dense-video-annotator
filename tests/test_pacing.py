import time
from types import SimpleNamespace

import pytest

from videocap.adapters import ChatClient
from videocap.config import Config, ModelConfig, VLMConfig


def _ok():
    message = SimpleNamespace(content="ok")
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _client(interval):
    client = ChatClient.__new__(ChatClient)
    client.model = "m"
    client.extra_body = {}
    client.max_tokens = None
    client.request_interval_sec = interval
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _ok()))
    )
    return client


def test_request_interval_is_optional_default_zero():
    cfg = ModelConfig.from_dict({"base_url": "https://x/v1", "api_key_env": "K", "model": "m"})
    assert cfg.request_interval_sec == 0.0
    vcfg = VLMConfig.from_dict({"base_url": "https://x/v1", "api_key_env": "K", "model": "m"})
    assert vcfg.request_interval_sec == 0.0
    config = Config.from_dict(
        {
            "vlm": {"base_url": "https://x/v1", "api_key_env": "K", "model": "m"},
            "llm": {"base_url": "https://x/v1", "api_key_env": "K", "model": "m"},
        }
    )
    assert "request_interval_sec" in config.to_dict()["vlm"]


def test_request_interval_rejects_negative():
    with pytest.raises(ValueError, match="request_interval_sec must be non-negative"):
        ModelConfig.from_dict(
            {
                "base_url": "https://x/v1",
                "api_key_env": "K",
                "model": "m",
                "request_interval_sec": -1,
            }
        )


def test_chat_client_paces_consecutive_requests():
    client = _client(0.15)
    t0 = time.monotonic()
    client.complete([{"role": "user", "content": "a"}])
    elapsed_first = time.monotonic() - t0
    assert elapsed_first < 0.1  # the first request is not delayed
    t1 = time.monotonic()
    client.complete([{"role": "user", "content": "b"}])
    elapsed_second = time.monotonic() - t1
    assert elapsed_second >= 0.1  # second request waits for the interval


def test_chat_client_without_interval_is_not_delayed():
    client = _client(0.0)
    t0 = time.monotonic()
    client.complete([{"role": "user", "content": "a"}])
    client.complete([{"role": "user", "content": "b"}])
    assert time.monotonic() - t0 < 0.1
