import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from videocap.adapters import ChatClient, ModelRequestError
from videocap.cli import main
from videocap.config import Config, ModelConfig
from videocap.providers import (
    doctor_model,
    is_local_endpoint,
    is_local_model,
    looks_like_secret,
    preset_table,
    resolve_api_key,
)


def test_mistral_preset_uses_current_vision_capable_model():
    from videocap.providers import get_preset

    preset = get_preset("mistral")
    assert preset.vlm_model == "mistral-small-latest"
    assert "pixtral-12b" not in preset.vlm_model
    # Both cloud presets that require keys still do; local ones don't.
    table = {item["name"]: item for item in preset_table()}
    assert table["mistral"]["vlm_needs_key"] is True and table["mistral"]["llm_needs_key"] is True
    assert table["ollama"]["vlm_needs_key"] is False and table["ollama"]["llm_needs_key"] is False


def test_secret_heuristics_detect_key_shapes_without_flagging_env_names():
    assert looks_like_secret("sk-abc1234567890abcdefXYZ")
    assert looks_like_secret("91778a7f72b148ff9c33f831ec3fdecc.B7gBDCktorFhYARl")
    assert looks_like_secret("AIzaSyD-abcdefghijklmnopqrstuvwxyz012345")
    assert not looks_like_secret("ZHIPU_API_KEY")
    assert not looks_like_secret("deepseek-flash")
    assert not looks_like_secret("https://api.deepseek.com")


def test_config_from_dict_rejects_literal_key_in_api_key_env_or_extra_body():
    bad = {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "sk-abc1234567890abcdefXYZ",
        "model": "deepseek-flash",
    }
    with pytest.raises(ValueError, match="literal API key material"):
        Config.from_dict(
            {
                "vlm": {
                    "base_url": "https://open.bigmodel.cn/api/paas/v4",
                    "api_key_env": "ZHIPU_API_KEY",
                    "model": "glm-4.6v-flash",
                },
                "llm": bad,
            }
        )
    with pytest.raises(ValueError, match="literal API key material"):
        Config.from_dict(
            {
                "vlm": {
                    "base_url": "https://open.bigmodel.cn/api/paas/v4",
                    "api_key_env": "ZHIPU_API_KEY",
                    "model": "glm-4.6v-flash",
                    "extra_body": {"note": "sk-abc1234567890abcdefXYZ"},
                },
                "llm": {
                    "base_url": "https://api.deepseek.com",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "model": "deepseek-flash",
                },
            }
        )


def test_local_detection_is_based_on_base_url_not_env_name():
    remote = ModelConfig(
        base_url="https://api.deepseek.com", api_key_env="LOCAL_API_KEY", model="deepseek-flash"
    )
    local = ModelConfig(
        base_url="http://127.0.0.1:11434/v1", api_key_env="SOME_KEY", model="qwen3-vl:8b"
    )
    assert not is_local_model(remote) and not is_local_endpoint(remote.base_url)
    assert is_local_model(local) and is_local_endpoint(local.base_url)
    with pytest.raises(RuntimeError, match="placeholder used for local endpoints"):
        resolve_api_key("LOCAL_API_KEY", local=False)
    assert resolve_api_key("LOCAL_API_KEY", local=True) == "local"


class _ModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/v1/models"):
            auth = self.headers.get("Authorization", "")
            if auth in {"Bearer good", "Bearer local"}:
                body = json.dumps({"data": [{"id": "qwen3-vl:8b"}, {"id": "other"}]}).encode()
                self.send_response(200)
            else:
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


def _server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def test_doctor_model_checks_local_endpoint_and_missing_model(monkeypatch):
    server, base = _server()
    try:
        monkeypatch.delenv("LOCAL_API_KEY", raising=False)
        ok = doctor_model(
            "vlm", ModelConfig(base_url=base, api_key_env="LOCAL_API_KEY", model="qwen3-vl:8b")
        )
        assert (
            ok["status"] == "ok" and ok["kind"] == "local" and "qwen3-vl:8b" in ok["served_models"]
        )
        missing = doctor_model(
            "vlm", ModelConfig(base_url=base, api_key_env="LOCAL_API_KEY", model="not-pulled:7b")
        )
        assert missing["status"] == "model_missing" and "not served" in missing["detail"]
        # Dead port → unreachable.
        dead = doctor_model(
            "vlm",
            ModelConfig(base_url="http://127.0.0.1:1/v1", api_key_env="LOCAL_API_KEY", model="x"),
            timeout_sec=1,
        )
        assert dead["status"] == "unreachable"
    finally:
        server.shutdown()
        server.server_close()


def test_doctor_model_reports_missing_key_and_auth_failure(monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY_ENV", raising=False)
    result = doctor_model(
        "vlm",
        ModelConfig(base_url="https://api.example/v1", api_key_env="NO_SUCH_KEY_ENV", model="m"),
    )
    assert result["status"] == "missing_key" and result["key_set"] is False
    server, base = _server()
    try:
        monkeypatch.setenv("TEST_PROVIDER_KEY", "good")
        good = doctor_model(
            "vlm", ModelConfig(base_url=base, api_key_env="TEST_PROVIDER_KEY", model="qwen3-vl:8b")
        )
        assert good["status"] == "ok" and good["kind"] == "local"
        monkeypatch.setenv("TEST_PROVIDER_KEY", "bad")
        bad = doctor_model(
            "vlm", ModelConfig(base_url=base, api_key_env="TEST_PROVIDER_KEY", model="qwen3-vl:8b")
        )
        assert bad["status"] == "auth_failed"
    finally:
        server.shutdown()
        server.server_close()


def test_cli_doctor_runs_check_and_fails_on_missing_key(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "vlm": {
                    "base_url": "http://127.0.0.1:1/v1",
                    "api_key_env": "LOCAL_API_KEY",
                    "model": "qwen3-vl:8b",
                },
                "llm": {
                    "base_url": "https://api.invalid/v1",
                    "api_key_env": "NO_SUCH_KEY_ENV",
                    "model": "deepseek-flash",
                },
            }
        )
    )
    monkeypatch.delenv("NO_SUCH_KEY_ENV", raising=False)
    with pytest.raises(SystemExit) as info:
        main(["doctor", "--config", str(config)])
    assert info.value.code == 1
    out = capsys.readouterr().out
    assert "FAIL llm" in out and "missing_key" in out


def test_cli_providers_check_accepts_a_preset_name(capsys):
    # OpenRouter preset: unset key → quick missing_key result without network calls.
    import os

    os.environ.pop("OPENROUTER_API_KEY", None)
    with pytest.raises(SystemExit):
        main(["providers", "--check", "--config", "openrouter"])
    out = capsys.readouterr().out
    assert "key_set=False" in out and "missing_key" in out


class _FakeAuthError(Exception):
    status_code = 401


def test_chat_client_converts_401_into_actionable_model_request_error(monkeypatch):
    client = ChatClient.__new__(ChatClient)
    client.model = "deepseek-flash"
    client.base_url = "https://api.deepseek.com"
    client.api_key_env = "DEEPSEEK_API_KEY"
    client.role = "llm"
    client.extra_body = {}
    client.max_tokens = None
    client.request_interval_sec = 0.0
    client._last_request_at = None

    class _Comp:
        @staticmethod
        def create(**kwargs):
            raise _FakeAuthError("Authentication Fails")

    class _Chat:
        completions = _Comp()

    client.client = type("C", (), {"chat": _Chat()})()
    with pytest.raises(ModelRequestError) as info:
        client.complete([{"role": "user", "content": "hi"}])
    message = str(info.value)
    assert "DEEPSEEK_API_KEY" in message and "HTTP 401" in message and "deepseek-flash" in message
