import json

import pytest
from test_qa import _two_event_record

from videocap.adapters import ResponseParseError
from videocap.qa import build_qa_record
from videocap.qa_review import parse_review, review_examples, review_qa_example
from videocap.qa_runner import run_qa


class _Chat:
    def __init__(self, replies, *, model="reviewer", max_tokens=3000):
        self.replies = list(replies)
        self.prompts = []
        self.model = model
        self.max_tokens = max_tokens

    def complete_parsed(self, messages, *, max_tokens, parse):
        self.prompts.append((messages, max_tokens))
        return parse(self.replies.pop(0))


class _LLM:
    def __init__(self, chat):
        self.chat = chat


def _example(index=0):
    record = _two_event_record()
    return build_qa_record(record)["examples"][index], record


def test_parse_review_accepts_supported_unsupported_and_uncertain():
    for verdict in ("supported", "unsupported", "uncertain"):
        assert parse_review(f'```json\\n{{"verdict": "{verdict}", "reason": "because"}}\\n```') == {
            "verdict": verdict,
            "reason": "because",
        }


def test_parse_review_rejects_other_verdicts_and_broken_json():
    with pytest.raises(ResponseParseError, match="one of"):
        parse_review('{"verdict": "true", "reason": "x"}')
    with pytest.raises(ResponseParseError, match="not valid JSON"):
        parse_review("{not json}")
    with pytest.raises(ResponseParseError, match="non-empty"):
        parse_review('{"verdict": "supported", "reason": ""}')


def test_review_example_uses_only_cited_events_and_keeps_verdict_separate():
    example, record = _example(8)
    chat = _Chat(['{"verdict": "unsupported", "reason": "Only the cited caption is missing."}'])
    llm = _LLM(chat)

    review = review_qa_example(example, record, llm)

    assert review == {
        "verdict": "unsupported",
        "reason": "Only the cited caption is missing.",
        "model": "reviewer",
    }
    prompt = chat.prompts[0][0][0]["content"]
    assert example["question"] in prompt and example["answer"] in prompt
    evidence = prompt.split("<EVIDENCE>", 1)[1].split("</EVIDENCE>", 1)[0]
    assert "walks into a meadow" in evidence
    assert "wakes up" not in evidence  # only the cited event is shown as evidence
    assert chat.prompts[0][1] == 3000
    assert "verdict" not in example and "reviews" not in example


def test_review_examples_covers_every_example_once():
    examples, record = _example(0)
    document = build_qa_record(record)["examples"]
    chat = _Chat(['{"verdict": "supported", "reason": "ok"}'] * len(document))

    reviews = review_examples(document, record, _LLM(chat))

    assert set(reviews) == {example["qa_id"] for example in document}
    assert len(chat.prompts) == len(document)
    assert {entry["verdict"] for entry in reviews.values()} == {"supported"}


def test_runner_writes_reviews_and_resume_skips_them(tmp_path):
    source = [_two_event_record()]
    first_chat = _Chat(['{"verdict": "supported", "reason": "ok"}'] * 100)
    first = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="reviewed",
        review_llm=_LLM(first_chat),
    )

    document = json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8"))
    assert "reviews" not in document
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    reviews = page["videos"][0]["reviews"]
    assert len(reviews) == len(document["examples"])
    assert all(entry["verdict"] == "supported" for entry in reviews.values())
    assert (first.run_dir / "review" / "demo.json").is_file()

    second_chat = _Chat([])  # would fail if called
    second = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="reviewed",
        resume=True,
        review_llm=_LLM(second_chat),
    )
    assert second.summary["succeeded"] == 1
    assert second_chat.prompts == []
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert page["videos"][0]["reviews"] == reviews


def test_runner_resume_with_a_different_reviewer_is_rejected(tmp_path):
    source = [_two_event_record()]
    run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="r",
        review_llm=_LLM(_Chat([], model="reviewer-a")),
    )
    with pytest.raises(ValueError, match="settings"):
        run_qa(
            source,
            output=tmp_path / "qa.jsonl",
            report=tmp_path / "report.json",
            output_root=tmp_path / "runs",
            run_id="r",
            resume=True,
            review_llm=_LLM(_Chat([], model="reviewer-b")),
        )


def test_cli_review_fails_when_report_missing_and_writes_verdicts(tmp_path, capsys, monkeypatch):
    source = [_two_event_record()]
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text(json.dumps(source[0]) + "\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        '{"vlm": {"base_url": "https://v/v1", "api_key_env": "K", "model": "v"}, '
        '"llm": {"base_url": "https://l/v1", "api_key_env": "K", "model": "m"}}',
        encoding="utf-8",
    )
    from videocap import cli

    chat = _Chat(['{"verdict": "unsupported", "reason": "not stated"}'] * 100)
    monkeypatch.setattr(cli, "LLM", lambda config: _LLM(chat))
    common = [
        "qa",
        str(annotations),
        "--output",
        str(tmp_path / "qa.jsonl"),
        "--output-root",
        str(tmp_path / "runs"),
        "--run-id",
        "review-cli",
        "--review-config",
        str(config),
    ]
    with pytest.raises(ValueError, match="requires --report"):
        cli.main(common)

    assert cli.main([*common, "--report", str(tmp_path / "qa-report.json")]) == 0
    report = json.loads((tmp_path / "qa-report.json").read_text(encoding="utf-8"))
    verdicts = report["videos"][0]["reviews"]
    assert len(verdicts) == len(report["videos"][0]["answer_grounding_f1"])
    assert {entry["verdict"] for entry in verdicts.values()} == {"unsupported"}
    # Review verifies without rewriting the exported QA records.
    assert "reviews" not in json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8"))


def test_failed_review_retries_the_video_without_exporting_partial_qa(tmp_path):
    source = [_two_event_record()]

    class _FlakyReviewChat(_Chat):
        def __init__(self, replies, *, fail_at=None):
            super().__init__(replies)
            self.count = 0
            self.fail_at = fail_at

        def complete_parsed(self, messages, *, max_tokens, parse):
            self.count += 1
            if self.fail_at == self.count:
                raise RuntimeError("review model unavailable")
            return super().complete_parsed(messages, max_tokens=max_tokens, parse=parse)

    all_supported = '{"verdict": "supported", "reason": "ok"}'
    first_chat = _FlakyReviewChat([all_supported] * 100, fail_at=4)
    first = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="partial-review",
        review_llm=_LLM(first_chat),
    )
    assert first.summary["succeeded"] == 0
    assert json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8") or "{}") == {}
    assert not (first.run_dir / "review" / "demo.json").exists()

    retry_chat = _FlakyReviewChat([all_supported] * 100)
    second = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="partial-review",
        resume=True,
        review_llm=_LLM(retry_chat),
    )
    assert second.summary["succeeded"] == 1
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    total_examples = len(page["videos"][0]["reviews"])
    assert retry_chat.count >= total_examples
