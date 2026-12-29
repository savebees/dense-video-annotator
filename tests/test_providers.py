import json

import pytest

from videocap.adapters import ChatClient
from videocap.config import Config
from videocap.providers import (
    PRESETS,
    get_preset,
    is_local_model,
    list_presets,
    preset_config,
    preset_config_document,
    preset_table,
    resolve_api_key,
    validate_provider_fields,
)


def test_cheapest_default_preset_uses_zhipu_vision_and_deepseek_flash():
    preset = get_preset("zhipu_deepseek")
    document = preset_config_document("zhipu_deepseek")
    assert document["vlm"]["base_url"] == "https://open.bigmodel.cn/api/paas/v4"
    assert document["vlm"]["model"] == "glm-4.6v-flash"
    assert document["vlm"]["api_key_env"] == "ZHIPU_API_KEY"
    assert document["llm"]["base_url"] == "https://api.deepseek.com"
    assert document["llm"]["model"] == "deepseek-flash"
    assert document["llm"]["api_key_env"] == "DEEPSEEK_API_KEY"
    # Thinking is disabled for deterministic structured output on both.
    assert document["vlm"]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert document["llm"]["extra_body"] == {"thinking": {"type": "disabled"}}
    config = preset_config("zhipu_deepseek")
    assert isinstance(config, Config)
    assert config.vlm.model == "glm-4.6v-flash" and config.llm.model == "deepseek-flash"
    assert preset.name in PRESETS


def test_every_preset_is_valid_config_and_uses_openai_compatible_urls():
    names = [preset.name for preset in list_presets()]
    assert len(names) == len(set(names)) >= 10
    for name, preset in PRESETS.items():
        document = preset_config_document(name)
        config = Config.from_dict(document)
        assert config.vlm.base_url.startswith(("https://", "http://"))
        assert config.llm.base_url.startswith(("https://", "http://"))
        assert "@" not in config.vlm.api_key_env and "API_KEY" in config.vlm.api_key_env
        assert "@" not in config.llm.api_key_env and "API_KEY" in config.llm.api_key_env
        assert preset.kind in {"cloud", "local"}
    assert {
        "siliconflow",
        "openai",
        "openrouter",
        "alibaba",
        "volcengine",
        "gemini",
        "groq",
        "mistral",
        "together",
        "vllm",
        "ollama",
    } <= set(names)


def test_local_presets_need_no_real_api_key_and_use_loopback_endpoints(tmp_path, monkeypatch):
    for name in ("vllm", "ollama"):
        config = preset_config(name)
        assert is_local_model(config.vlm) and is_local_model(config.llm)
        assert "127.0.0.1" in config.vlm.base_url
        monkeypatch.delenv("LOCAL_API_KEY", raising=False)
        monkeypatch.delenv("VIDEOCAP_LOCAL_API_KEY", raising=False)
        assert resolve_api_key(config.vlm.api_key_env, local=True) == "local"
        # ChatClient construction would normally need a key; the local path supplies a placeholder.
        monkeypatch.setenv("LOCAL_API_KEY", "anything")
        assert resolve_api_key(config.vlm.api_key_env, local=True) == "anything"
        client = ChatClient(config.llm)
        assert client.model == config.llm.model


def test_cloud_provider_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ZHIPU_API_KEY"):
        resolve_api_key("ZHIPU_API_KEY", local=False)
    config = preset_config("zhipu_deepseek")
    with pytest.raises(RuntimeError, match="ZHIPU_API_KEY"):
        ChatClient(config.vlm)


def test_local_endpoint_with_external_key_env_only_warns():
    config = Config.from_dict(
        {
            "vlm": {
                "base_url": "http://127.0.0.1:11434/v1",
                "api_key_env": "SOME_KEY",
                "model": "qwen3-vl:8b",
            },
            "llm": {
                "base_url": "https://api.deepseek.com",
                "api_key_env": "DEEPSEEK_API_KEY",
                "model": "deepseek-flash",
            },
        }
    )
    warnings = validate_provider_fields(config)
    assert len(warnings) == 1 and "LOCAL_API_KEY" in warnings[0]


def test_provider_table_marks_local_presets_as_not_needing_a_key():
    table = {item["name"]: item for item in preset_table()}
    for name in ("vllm", "ollama"):
        assert table[name]["kind"] == "local" and table[name]["needs_key"] is False
    assert table["siliconflow"]["needs_key"] is True
    for item in table.values():
        assert item["vlm_api_key_env"] and item["llm_api_key_env"]


def test_example_config_is_the_new_default_pair():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    for name in ("configs/videocap.json", "videocap/default_config.json"):
        document = json.loads((repo / name).read_text())
        assert (
            document["vlm"]["model"] == "glm-4.6v-flash"
            and document["vlm"]["api_key_env"] == "ZHIPU_API_KEY"
        )
        assert (
            document["llm"]["model"] == "deepseek-flash"
            and document["llm"]["api_key_env"] == "DEEPSEEK_API_KEY"
        )


def test_cli_providers_lists_and_writes_a_preset_config(tmp_path, capsys):
    from videocap.cli import main

    assert main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "zhipu_deepseek" in out and "ollama" in out and "vllm" in out

    target = tmp_path / "config.json"
    assert main(["providers", "--config", "ollama", "--output", str(target)]) == 0
    document = json.loads(target.read_text())
    assert document["vlm"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert Config.from_dict(document).llm.model == "qwen3-vl:8b"
    with pytest.raises(ValueError, match="--output requires"):
        main(["providers", "--output", str(target)])
    with pytest.raises(ValueError, match="unknown provider preset"):
        main(["providers", "--config", "does-not-exist"])
