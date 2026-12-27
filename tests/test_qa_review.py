import json

import pytest
from test_qa import _two_event_record

from videocap.adapters import ResponseParseError
from videocap.qa import build_qa_record
from videocap.qa_review import (
    parse_review,
    parse_review_batch,
    review_examples,
    review_missing_examples,
    summarize_reviews,
)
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


def _batch_reply(examples, verdict="supported"):
    return json.dumps(
        [
            {"qa_id": example["qa_id"], "verdict": verdict, "reason": "checked"}
            for example in examples
        ]
    )


def _examples():
    record = _two_event_record()
    return build_qa_record(record)["examples"], record


def test_parse_review_accepts_supported_unsupported_and_uncertain():
    for verdict in ("supported", "unsupported", "uncertain"):
        parsed = parse_review(
            "```json\n" + json.dumps({"verdict": verdict, "reason": "because"}) + "\n```"
        )
        assert parsed == {"verdict": verdict, "reason": "because"}


def test_parse_review_rejects_other_verdicts_and_broken_json():
    with pytest.raises(ResponseParseError, match="one of"):
        parse_review('{"verdict": "true", "reason": "x"}')
    with pytest.raises(ResponseParseError, match="not valid JSON"):
        parse_review("{not json}")
    with pytest.raises(ResponseParseError, match="non-empty"):
        parse_review('{"verdict": "supported", "reason": ""}')


def test_review_examples_uses_one_request_for_the_whole_video():
    examples, record = _examples()
    chat = _Chat([_batch_reply(examples)])

    reviews = review_examples(examples, record, _LLM(chat))

    assert len(chat.prompts) == 1
    prompt = chat.prompts[0][0][0]["content"]
    assert chat.prompts[0][1] == 3000
    for example in examples:
        assert example["qa_id"] in prompt
    assert set(reviews) == {example["qa_id"] for example in examples}
    assert all(
        entry == {"verdict": "supported", "reason": "checked", "model": "reviewer"}
        for entry in reviews.values()
    )


def test_review_prompt_contains_only_each_items_cited_evidence():
    examples, record = _examples()
    example = examples[8]  # event_0001 grounding: "The rabbit walks into a meadow."
    chat = _Chat([_batch_reply([example])])

    result = review_examples([example], record, _LLM(chat), model_name="custom")

    prompt = chat.prompts[0][0][0]["content"]
    evidence = prompt.split("<EVIDENCE>", 1)[1].split("</EVIDENCE>", 1)[0]
    assert "walks into a meadow" in evidence
    assert "wakes up" not in evidence
    assert list(result[example["qa_id"]]) == ["verdict", "reason", "model"]
    assert "verdict" not in example


def test_parse_review_batch_requires_every_qa_id_exactly_once():
    expected = ["a", "b"]
    reply = json.dumps(
        [
            {"qa_id": "a", "verdict": "supported", "reason": "ok"},
            {"qa_id": "b", "verdict": "uncertain", "reason": "unclear"},
        ]
    )
    assert set(parse_review_batch(reply, expected)) == {"a", "b"}
    with pytest.raises(ResponseParseError, match="omitted"):
        parse_review_batch(
            json.dumps([{"qa_id": "a", "verdict": "supported", "reason": "x"}]), expected
        )
    with pytest.raises(ResponseParseError, match="unknown qa_id"):
        parse_review_batch(
            json.dumps(
                [
                    {"qa_id": "a", "verdict": "supported", "reason": "x"},
                    {"qa_id": "z", "verdict": "supported", "reason": "x"},
                ]
            ),
            expected,
        )
    with pytest.raises(ResponseParseError, match="repeated"):
        parse_review_batch(
            json.dumps(
                [
                    {"qa_id": "a", "verdict": "supported", "reason": "x"},
                    {"qa_id": "a", "verdict": "supported", "reason": "x"},
                ]
            ),
            expected,
        )
    with pytest.raises(ResponseParseError, match="JSON array"):
        parse_review_batch("not json", expected)


def test_review_missing_examples_only_sends_unreviewed_items():
    examples, record = _examples()
    already = {examples[0]["qa_id"]: {"verdict": "supported", "reason": "old", "model": "m"}}
    pending = examples[1:]
    chat = _Chat([_batch_reply(pending, "unsupported")])

    results = review_missing_examples(examples, record, _LLM(chat), already)

    assert len(chat.prompts) == 1
    assert examples[0]["qa_id"] not in chat.prompts[0][0][0]["content"]
    assert set(results) == {example["qa_id"] for example in pending}
    assert {entry["verdict"] for entry in results.values()} == {"unsupported"}


def test_review_missing_examples_skips_the_model_when_nothing_is_pending():
    examples, record = _examples()
    already = {e["qa_id"]: {"verdict": "supported", "reason": "ok"} for e in examples}
    chat = _Chat([])
    assert review_missing_examples(examples, record, _LLM(chat), already) == {}
    assert chat.prompts == []


def test_summarize_reviews_counts_by_video_and_model():
    summary = summarize_reviews(
        [
            {
                "video_id": "a",
                "reviews": {
                    "q1": {"verdict": "supported", "model": "m1"},
                    "q2": {"verdict": "unsupported", "model": "m1"},
                    "q3": {"verdict": "uncertain", "model": "m2"},
                },
            },
            {"video_id": "b", "reviews": {"q4": {"verdict": "supported", "model": "m1"}}},
        ]
    )
    assert summary["by_video"]["a"] == {"supported": 1, "unsupported": 1, "uncertain": 1}
    assert summary["by_video"]["b"]["supported"] == 1
    assert summary["by_model"]["m1"] == {"supported": 2, "unsupported": 1, "uncertain": 0}
    assert summary["by_model"]["m2"]["uncertain"] == 1


def test_runner_writes_batched_reviews_and_summary(tmp_path):
    source = [_two_event_record()]
    chat = _Chat([_batch_reply(_examples()[0], "uncertain")])
    result = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="reviewed",
        review_llm=_LLM(chat),
    )

    assert len(chat.prompts) == 1
    document = json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8"))
    assert "reviews" not in document
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    reviews = page["videos"][0]["reviews"]
    assert len(reviews) == len(document["examples"])
    assert {entry["verdict"] for entry in reviews.values()} == {"uncertain"}
    assert page["review_summary"] == {
        "by_video": {"demo": {"supported": 0, "unsupported": 0, "uncertain": len(reviews)}},
        "by_model": {"reviewer": {"supported": 0, "unsupported": 0, "uncertain": len(reviews)}},
    }
    assert (result.run_dir / "review" / "demo.json").is_file()


def test_runner_resume_skips_reviews_that_are_already_saved(tmp_path):
    source = [_two_event_record()]
    first = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="reviewed",
        review_llm=_LLM(_Chat([_batch_reply(_examples()[0])])),
    )
    saved = json.loads((first.run_dir / "review" / "demo.json").read_text(encoding="utf-8"))

    chat = _Chat([])  # would fail if called
    second = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="reviewed",
        resume=True,
        review_llm=_LLM(chat),
    )
    assert second.summary["succeeded"] == 1
    assert chat.prompts == []
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert page["videos"][0]["reviews"] == saved


def test_resumed_review_retries_only_qa_ids_missing_from_the_checkpoint(tmp_path):
    source = [_two_event_record()]
    examples, _ = _examples()

    # A completed reviewed run, then simulate an interrupted checkpoint that only has the
    # verdicts of the first three examples; resume must review only the rest.
    first_chat = _Chat([_batch_reply(examples)])
    run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="resume-review",
        review_llm=_LLM(first_chat),
    )
    checkpoint_path = tmp_path / "runs" / "resume-review" / "review" / "demo.json"
    partial_ids = {example["qa_id"] for example in examples[:3]}
    partial = {
        qa_id: entry
        for qa_id, entry in json.loads(checkpoint_path.read_text()).items()
        if qa_id in partial_ids
    }
    assert set(partial) == partial_ids
    checkpoint_path.write_text(json.dumps(partial), encoding="utf-8")
    remaining = [example for example in examples if example["qa_id"] not in partial]

    retry_chat = _Chat([_batch_reply(remaining)])
    run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="resume-review",
        resume=True,
        review_llm=_LLM(retry_chat),
    )
    assert len(retry_chat.prompts) == 1
    sent = retry_chat.prompts[0][0][0]["content"]
    for qa_id in partial:
        assert qa_id not in sent
    page = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert len(page["videos"][0]["reviews"]) == len(examples)
    assert page["review_summary"]["by_video"]["demo"]["supported"] == len(examples)


def test_runner_resume_with_a_different_reviewer_is_rejected(tmp_path):
    source = [_two_event_record()]
    run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="r",
        review_llm=_LLM(_Chat([_batch_reply(_examples()[0])], model="reviewer-a")),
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


def test_failed_review_retries_the_video_without_exporting_partial_qa(tmp_path):
    source = [_two_event_record()]

    class _FlakyReviewChat(_Chat):
        def __init__(self, replies):
            super().__init__(replies)
            self.count = 0
            self.fail_at = 1

        def complete_parsed(self, messages, *, max_tokens, parse):
            self.count += 1
            if self.fail_at == self.count:
                raise RuntimeError("review model unavailable")
            return super().complete_parsed(messages, max_tokens=max_tokens, parse=parse)

    first = run_qa(
        source,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="partial-review",
        review_llm=_LLM(_FlakyReviewChat([_batch_reply(_examples()[0])])),
    )
    assert first.summary["succeeded"] == 0
    assert (tmp_path / "qa.jsonl").read_text(encoding="utf-8") == ""
    assert not (first.run_dir / "review" / "demo.json").exists()

    retry_chat = _Chat([_batch_reply(_examples()[0])])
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
    assert len(page["videos"][0]["reviews"]) == len(_examples()[0])
    assert page["review_summary"]["by_model"]["reviewer"]["supported"] == len(_examples()[0])


def test_cli_review_fails_when_report_missing_and_writes_verdicts(tmp_path, monkeypatch):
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

    chat = _Chat([_batch_reply(_examples()[0], "unsupported")])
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
    assert report["review_summary"]["by_video"]["demo"]["unsupported"] == len(verdicts)
    assert "reviews" not in json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8"))
