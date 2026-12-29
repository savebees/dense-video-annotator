"""Provider presets for common OpenAI-compatible VLM/LLM endpoints and local runtimes.

A preset is only configuration data plus documentation: every provider must expose the
OpenAI Chat Completions protocol (``/chat/completions`` with ``image_url`` data-URI support
for the VLM). API keys are always referenced through environment variable names, never
stored in presets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from videocap.config import Config, ModelConfig


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    label: str
    kind: str  # "cloud" or "local"
    vlm_base_url: str
    vlm_api_key_env: str
    vlm_model: str
    llm_base_url: str
    llm_api_key_env: str
    llm_model: str
    notes: str = ""
    vlm_defaults: dict[str, Any] | None = None
    llm_defaults: dict[str, Any] | None = None

    def vlm_config(self) -> dict[str, Any]:
        return {
            "base_url": self.vlm_base_url,
            "api_key_env": self.vlm_api_key_env,
            "model": self.vlm_model,
            **(self.vlm_defaults or {}),
        }

    def llm_config(self) -> dict[str, Any]:
        return {
            "base_url": self.llm_base_url,
            "api_key_env": self.llm_api_key_env,
            "model": self.llm_model,
            **(self.llm_defaults or {}),
        }

    def config_document(self) -> dict[str, Any]:
        return {
            "pipeline": {},
            "vlm": {**self.vlm_config(), "frame_height": 460},
            "llm": self.llm_config(),
        }


_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        name="zhipu_deepseek",
        label="Zhipu GLM-4.6V-Flash (VLM) + DeepSeek deepseek-flash (LLM)",
        kind="cloud",
        vlm_base_url="https://open.bigmodel.cn/api/paas/v4",
        vlm_api_key_env="ZHIPU_API_KEY",
        vlm_model="glm-4.6v-flash",
        vlm_defaults={"extra_body": {"thinking": {"type": "disabled"}}},
        llm_base_url="https://api.deepseek.com",
        llm_api_key_env="DEEPSEEK_API_KEY",
        llm_model="deepseek-flash",
        llm_defaults={"extra_body": {"thinking": {"type": "disabled"}}},
        notes="Cheapest default pair: free Zhipu vision + DeepSeek flash (off-peak half price).",
    ),
    ProviderPreset(
        name="siliconflow",
        label="SiliconFlow (Qwen3-VL + Qwen/DeepSeek LLM)",
        kind="cloud",
        vlm_base_url="https://api.siliconflow.cn/v1",
        vlm_api_key_env="SILICONFLOW_API_KEY",
        vlm_model="Qwen/Qwen3-VL-32B-Instruct",
        llm_base_url="https://api.siliconflow.cn/v1",
        llm_api_key_env="SILICONFLOW_API_KEY",
        llm_model="deepseek-ai/DeepSeek-V4.1-Flash",
        notes="One key covers both models; also offers Qwen3-VL-8B-Instruct at lower cost.",
    ),
    ProviderPreset(
        name="openai",
        label="OpenAI (GPT-6 Luna for both VLM and LLM)",
        kind="cloud",
        vlm_base_url="https://api.openai.com/v1",
        vlm_api_key_env="OPENAI_API_KEY",
        vlm_model="gpt-6-luna",
        llm_base_url="https://api.openai.com/v1",
        llm_api_key_env="OPENAI_API_KEY",
        llm_model="gpt-6-luna",
        notes="GPT-6 Luna accepts images and text ($0.10/$0.50 per M). GPT-5.6 Luna also works.",
    ),
    ProviderPreset(
        name="openrouter",
        label="OpenRouter (multi-provider gateway)",
        kind="cloud",
        vlm_base_url="https://openrouter.ai/api/v1",
        vlm_api_key_env="OPENROUTER_API_KEY",
        vlm_model="qwen/qwen3-vl-30b-a3b-instruct",
        llm_base_url="https://openrouter.ai/api/v1",
        llm_api_key_env="OPENROUTER_API_KEY",
        llm_model="openai/gpt-6-luna",
        notes="Use any model id from https://openrouter.ai/models; free variants are rate limited.",
    ),
    ProviderPreset(
        name="alibaba",
        label="Alibaba Cloud Model Studio / Bailian (Qwen3-VL-Plus + Qwen-Plus)",
        kind="cloud",
        vlm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        vlm_api_key_env="DASHSCOPE_API_KEY",
        vlm_model="qwen3-vl-plus",
        llm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        llm_api_key_env="DASHSCOPE_API_KEY",
        llm_model="qwen-plus",
        notes="OpenAI-compatible endpoint; cheaper vision option qwen3-vl-flash.",
    ),
    ProviderPreset(
        name="volcengine",
        label="Volcengine Ark (Doubao vision + Doubao text)",
        kind="cloud",
        vlm_base_url="https://ark.cn-beijing.volces.com/api/v3",
        vlm_api_key_env="ARK_API_KEY",
        vlm_model="doubao-seed-2-2-turbo-261215",
        llm_base_url="https://ark.cn-beijing.volces.com/api/v3",
        llm_api_key_env="ARK_API_KEY",
        llm_model="doubao-seed-2-2-turbo-261215",
        notes=(
            "Multimodal flagship; older doubao-seed-1-6-vision models may be retired. "
            "Use an id enabled in Ark console."
        ),
    ),
    ProviderPreset(
        name="gemini",
        label="Google Gemini (OpenAI-compatible endpoint)",
        kind="cloud",
        vlm_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        vlm_api_key_env="GEMINI_API_KEY",
        vlm_model="gemini-3.8-flash",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        llm_api_key_env="GEMINI_API_KEY",
        llm_model="gemini-3.8-flash",
        notes="Current Flash model on the official OpenAI compatibility endpoint.",
    ),
    ProviderPreset(
        name="groq",
        label="Groq (fast hosted inference)",
        kind="cloud",
        vlm_base_url="https://api.groq.com/openai/v1",
        vlm_api_key_env="GROQ_API_KEY",
        vlm_model="meta-llama/llama-4-scout-17b-16e-instruct",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key_env="GROQ_API_KEY",
        llm_model="llama-3.3-70b-versatile",
        notes="Model availability changes frequently; check console.groq.com/docs/models.",
    ),
    ProviderPreset(
        name="mistral",
        label="Mistral (Pixtral vision + Mistral Small)",
        kind="cloud",
        vlm_base_url="https://api.mistral.ai/v1",
        vlm_api_key_env="MISTRAL_API_KEY",
        vlm_model="pixtral-12b-2409",
        llm_base_url="https://api.mistral.ai/v1",
        llm_api_key_env="MISTRAL_API_KEY",
        llm_model="mistral-small-latest",
        notes="Check the current model list at console.mistral.ai.",
    ),
    ProviderPreset(
        name="together",
        label="Together AI (Qwen3-VL + Llama)",
        kind="cloud",
        vlm_base_url="https://api.together.ai/v1",
        vlm_api_key_env="TOGETHER_API_KEY",
        vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
        llm_base_url="https://api.together.ai/v1",
        llm_api_key_env="TOGETHER_API_KEY",
        llm_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        notes="OpenAI-compatible endpoint per docs.together.ai.",
    ),
    ProviderPreset(
        name="vllm",
        label="Local vLLM server (OpenAI-compatible)",
        kind="local",
        vlm_base_url="http://127.0.0.1:8000/v1",
        vlm_api_key_env="LOCAL_API_KEY",
        vlm_model="Qwen/Qwen3-VL-8B-Instruct",
        llm_base_url="http://127.0.0.1:8000/v1",
        llm_api_key_env="LOCAL_API_KEY",
        llm_model="Qwen/Qwen3-VL-8B-Instruct",
        notes="Run: vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000; any non-empty key works.",
    ),
    ProviderPreset(
        name="ollama",
        label="Local Ollama (OpenAI-compatible /v1)",
        kind="local",
        vlm_base_url="http://127.0.0.1:11434/v1",
        vlm_api_key_env="LOCAL_API_KEY",
        vlm_model="qwen3-vl:8b",
        llm_base_url="http://127.0.0.1:11434/v1",
        llm_api_key_env="LOCAL_API_KEY",
        llm_model="qwen3-vl:8b",
        notes="Run: ollama pull qwen3-vl:8b; a text model such as llama3.1:8b works for the LLM.",
    ),
)

PRESETS: dict[str, ProviderPreset] = {preset.name: preset for preset in _PRESETS}
LOCAL_API_KEY_ENVS = {"LOCAL_API_KEY"}


def list_presets() -> list[ProviderPreset]:
    return list(_PRESETS)


def get_preset(name: str) -> ProviderPreset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(
            f"unknown provider preset {name!r}; choose one of {', '.join(PRESETS)}"
        ) from None


def preset_table() -> list[dict[str, Any]]:
    return [
        {
            "name": preset.name,
            "label": preset.label,
            "kind": preset.kind,
            "vlm_base_url": preset.vlm_base_url,
            "vlm_api_key_env": preset.vlm_api_key_env,
            "vlm_model": preset.vlm_model,
            "llm_base_url": preset.llm_base_url,
            "llm_api_key_env": preset.llm_api_key_env,
            "llm_model": preset.llm_model,
            "notes": preset.notes,
            "needs_key": preset.vlm_api_key_env not in LOCAL_API_KEY_ENVS,
        }
        for preset in _PRESETS
    ]


def is_local_model(config: ModelConfig) -> bool:
    """True when the endpoint points at localhost/loopback or a local runtime default."""

    from urllib.parse import urlparse

    host = urlparse(config.base_url).hostname or ""
    return host in {"127.0.0.1", "localhost", "::1"} or config.api_key_env in LOCAL_API_KEY_ENVS


def resolve_api_key(api_key_env: str, *, local: bool = False) -> str:
    """Read a key from the environment; local endpoints fall back to a placeholder key."""

    import os

    value = os.getenv(api_key_env)
    if value:
        return value
    if local:
        return os.getenv("VIDEOCAP_LOCAL_API_KEY") or "local"
    raise RuntimeError(f"missing API key environment variable: {api_key_env}")


def preset_config_document(name: str) -> dict[str, Any]:
    return get_preset(name).config_document()


def preset_config(name: str) -> Config:
    return Config.from_dict(preset_config_document(name))


def validate_provider_fields(config: Config) -> list[str]:
    """Return non-fatal warnings for likely misconfigurations (wrong env, local host)."""

    warnings: list[str] = []
    for role, model in (("vlm", config.vlm), ("llm", config.llm)):
        if model.api_key_env not in LOCAL_API_KEY_ENVS and is_local_model(model):
            warnings.append(
                f"{role}: local endpoint {model.base_url} is configured with API key env "
                f"{model.api_key_env}; if the server needs no key, set api_key_env to LOCAL_API_KEY"
            )
    return warnings


__all__ = [
    "LOCAL_API_KEY_ENVS",
    "PRESETS",
    "ProviderPreset",
    "get_preset",
    "is_local_model",
    "list_presets",
    "preset_config",
    "preset_config_document",
    "preset_table",
    "resolve_api_key",
    "validate_provider_fields",
]
