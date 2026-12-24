from types import SimpleNamespace

from videocap.adapters import ChatClient
from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM
from videocap.config import ModelConfig, VLMConfig
from videocap.qa import generate_qa
from videocap.structured import DIMENSIONS, ProcessingWindow, WindowCaption


def _completion(content="ok"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _client(configured):
    client = ChatClient.__new__(ChatClient)
    client.model = "m"
    client.extra_body = {}
    client.max_tokens = configured
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _completion()

    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client, calls


def test_configured_budget_is_used_by_default_and_can_be_overridden():
    client, calls = _client(8000)

    client.complete([{"role": "user", "content": "hi"}])
    client.complete([{"role": "user", "content": "hi"}], max_tokens=100)

    assert [call["max_tokens"] for call in calls] == [8000, 100]
    assert calls[0]["temperature"] == 0
    assert "extra_body" not in calls[0]


def test_unset_budget_is_omitted_from_the_request_body():
    client, calls = _client(None)

    client.complete([{"role": "user", "content": "hi"}])

    assert "max_tokens" not in calls[0]
    assert calls[0]["temperature"] == 0


def test_llm_stages_pass_the_configured_budget():
    llm = LLM.__new__(LLM)
    llm.chat = ChatClient.__new__(ChatClient)
    llm.chat.max_tokens = 6400
    seen = []

    def complete_parsed(messages, *, max_tokens, parse):
        seen.append(max_tokens)
        return ()

    llm.chat.complete_parsed = complete_parsed
    windows = (ProcessingWindow("W0001", 0, 1_000, (0, 999)),)
    captions = (WindowCaption("W0001", {name: name for name in DIMENSIONS}, (0, 999)),)
    llm.propose_events(windows, captions)
    assert seen == [6400]

    seen.clear()
    from videocap.structured import EventCaption, EventWindow

    event = EventCaption(EventWindow("event_0000", 0, 1000, (0, 1000)), "Event caption.", (0, 1000))
    llm.chat.complete_parsed = lambda messages, *, max_tokens, parse: (
        seen.append(max_tokens) or {name: "x" for name in DIMENSIONS}
    )
    llm.merge_global_caption(windows, captions, (event,))
    assert seen == [6400]


def test_every_vlm_stage_uses_the_configured_budget():
    from videocap.structured import EventProposal, EventWindow

    sample = SimpleNamespace(video_id="v", duration_ms=1000, video_path="v.mp4")
    window = ProcessingWindow("W0001", 0, 1000, (0, 999))
    proposal = EventProposal("event_0000", ("W0001",), "An activity.", 0, 1000)

    def vlm_with_chat(responses):
        vlm = VLM.__new__(VLM)
        vlm.max_tokens = 9000
        vlm.frame_height = 460
        vlm._frames = {}
        vlm._image = lambda sample, timestamp: "data:image/jpeg;base64,AA=="
        seen = []

        class Completions:
            def create(self, **kwargs):
                seen.append(kwargs.get("max_tokens"))
                text = responses.pop(0)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
                )

        chat = ChatClient.__new__(ChatClient)
        chat.model = "m"
        chat.extra_body = {}
        chat.max_tokens = 9000
        chat.max_parse_retries = 0
        chat.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        vlm.chat = chat
        return vlm, seen

    # Window caption.
    window_json = "\n".join(f"[{name}]\n{name} caption" for name in DIMENSIONS)
    vlm, seen = vlm_with_chat([window_json])
    vlm.caption_window(sample, window)
    assert seen == [9000]

    # Coarse + fine boundary review.
    vlm, seen = vlm_with_chat(["STATUS: OK\nSTART_MS: 0\nEND_MS: 999", "START_MS: 0\nEND_MS: 999"])
    event = vlm.review_event_boundary(sample, proposal, (window,))
    assert seen == [9000, 9000]
    assert event is not None
    assert (event.start_ms, event.end_ms) == (0, 999)

    # Event caption.
    vlm, seen = vlm_with_chat(["A complete event caption."])
    vlm.caption_event(sample, EventWindow("event_0000", 0, 1000, (0, 1000)))
    assert seen == [9000]


def test_vlm_explicit_budget_takes_precedence_over_configured_default():
    vlm = VLM.__new__(VLM)
    vlm.max_tokens = 9000
    vlm._messages = lambda *args, **kwargs: []
    seen = []
    vlm.chat = SimpleNamespace(
        complete=lambda messages, *, max_tokens: seen.append(max_tokens) or "x",
        complete_parsed=lambda messages, *, max_tokens, parse: (
            seen.append(max_tokens) or parse("x")
        ),
    )
    assert vlm._complete(SimpleNamespace(video_id="v"), "p", (0,)) == "x"
    vlm._complete(SimpleNamespace(video_id="v"), "p", (0,), max_tokens=1200)
    assert seen == [9000, 1200]
    vlm._complete_parsed(SimpleNamespace(video_id="v"), "p", (0,), lambda text: text)
    assert seen == [9000, 1200, 9000]
    vlm.max_tokens = None
    vlm._complete(SimpleNamespace(video_id="v"), "p", (0,))
    assert seen == [9000, 1200, 9000, None]


def test_a_configured_budget_replaces_the_event_caption_fallback():
    vlm = VLM.__new__(VLM)
    vlm.max_tokens = 1400
    seen = []
    vlm._messages = lambda *args, **kwargs: []
    vlm.chat = SimpleNamespace(
        complete=lambda messages, *, max_tokens: seen.append(max_tokens) or "x"
    )
    vlm.caption_event(
        SimpleNamespace(video_id="v"),
        SimpleNamespace(event_id="e", start_ms=0, end_ms=1000, evidence_frames_ms=(0, 1000)),
    )
    assert seen == [1400]


def _record():
    return {
        "schema_version": "videocap/v0.2",
        "video_id": "v",
        "duration_ms": 1000,
        "captions": {name: "x" for name in DIMENSIONS},
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": 1000,
                "evidence_frames_ms": [0, 999],
                "caption": "x",
            }
        ],
    }


def test_qa_generation_passes_the_configured_llm_budget():
    llm = LLM.__new__(LLM)
    llm.chat = ChatClient.__new__(ChatClient)
    llm.chat.max_tokens = 7000
    seen = []

    def complete_parsed(messages, *, max_tokens, parse):
        seen.append(max_tokens)
        return [
            {
                "task": "event_understanding",
                "question": "What happens?",
                "answer": "Something.",
                "event_ids": ["event_0000"],
                "evidence_frames_ms": [500],
            }
        ]

    llm.chat.complete_parsed = complete_parsed
    generated = generate_qa(_record(), llm)
    assert seen == [7000]
    assert generated["examples"][0]["qa_id"] == "v__generated_0000"


def test_config_keeps_optional_budget_per_model():
    config = VLMConfig.from_dict(
        {"base_url": "https://x/v1", "api_key_env": "K", "model": "m", "max_tokens": 4096}
    )
    assert config.max_tokens == 4096
    llm_config = ModelConfig.from_dict({"base_url": "u", "api_key_env": "K", "model": "m"})
    assert llm_config.max_tokens is None
