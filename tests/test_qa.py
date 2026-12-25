import json

import pytest

from videocap.cli import main
from videocap.qa import (
    QA_ANSWER_F1_MIN,
    build_qa_record,
    derive_choice_qa,
    derive_qa,
    generate_qa,
    parse_generated_qa,
    validate_qa_provenance,
)
from videocap.schema import validate_qa_record


def test_derive_qa_uses_video_understanding_tasks():
    record = {
        "schema_version": "videocap/v0.2",
        "video_id": "demo",
        "duration_ms": 10_000,
        "captions": {
            "short": "A rabbit leaves its burrow.",
            "main_object": "A rabbit wakes, stretches, and walks outside.",
            "background": "The scene moves from a burrow to a meadow.",
            "camera": "Wide shots alternate with close-ups.",
            "detailed": "A rabbit wakes, exits its burrow, and enters a meadow.",
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 1_000,
                "end_ms": 4_000,
                "evidence_frames_ms": [1_500, 3_500],
                "caption": "The rabbit leaves its burrow.",
            }
        ],
    }

    result = derive_qa(record, split="train")
    by_task = {example["task"]: example for example in result["examples"]}

    assert set(by_task) == {
        "video_summary",
        "action_recognition",
        "scene_transition",
        "camera_understanding",
        "temporal_reasoning",
        "event_understanding",
        "temporal_grounding",
    }
    assert by_task["temporal_grounding"]["answer"] == "From 1000 ms to 4000 ms."
    assert by_task["temporal_grounding"]["provenance"] == {
        "event_ids": ["event_0000"],
        "evidence_frames_ms": [1_500, 3_500],
    }


def _two_event_record():
    return {
        "schema_version": "videocap/v0.2",
        "video_id": "demo",
        "duration_ms": 10_000,
        "captions": {
            "short": "A rabbit leaves its burrow.",
            "main_object": "A rabbit wakes, stretches, and walks outside.",
            "background": "The scene moves from a burrow to a meadow.",
            "camera": "Wide shots alternate with close-ups.",
            "detailed": "A rabbit wakes, stretches, exits its burrow, and enters a meadow.",
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 1_000,
                "end_ms": 3_500,
                "evidence_frames_ms": [1_500, 3_000],
                "caption": "The rabbit wakes up.",
            },
            {
                "event_id": "event_0001",
                "start_ms": 5_000,
                "end_ms": 8_000,
                "evidence_frames_ms": [5_500, 7_500],
                "caption": "The rabbit walks into a meadow.",
            },
        ],
    }


def test_choice_qa_uses_event_boundaries_as_distractors():
    record = _two_event_record()

    result = derive_choice_qa(record)

    assert len(result["examples"]) == 2
    for example, event in zip(result["examples"], record["events"], strict=True):
        assert example["task"] == "temporal_grounding_choice"
        assert example["answer"] == (f"From {event['start_ms']} ms to {event['end_ms']} ms.")
        assert example["answer"] in example["choices"]
        assert len(example["choices"]) == 4
        assert len(set(example["choices"])) == 4
        assert example["provenance"] == {
            "event_ids": [event["event_id"]],
            "evidence_frames_ms": event["evidence_frames_ms"],
        }
    assert derive_choice_qa(record) == result
    validate_qa_record(build_qa_record(record))


def test_choice_qa_is_skipped_when_no_distractor_boundary_exists():
    record = _two_event_record()
    record["events"] = record["events"][:1]

    assert derive_choice_qa(record)["examples"] == []


def test_build_qa_record_extends_template_examples_with_choices():
    record = _two_event_record()

    document = build_qa_record(record)

    assert len(document["examples"]) == 5 + 2 * len(record["events"]) + 2
    assert any(example["task"] == "temporal_grounding_choice" for example in document["examples"])
    validate_qa_record(document)
    assert "choices" not in document["examples"][0]


def test_parse_generated_qa_extracts_a_fenced_json_array():
    record = _two_event_record()
    text = json.dumps(
        [
            {
                "task": "temporal_reasoning",
                "question": "What happens after the rabbit wakes up?",
                "answer": "It walks into a meadow.",
                "event_ids": ["event_0001"],
                "evidence_frames_ms": [5_000, 8_000],
            }
        ]
    )

    parsed = parse_generated_qa(f"```json\n{text}\n```", record)

    assert parsed == [
        {
            "task": "temporal_reasoning",
            "question": "What happens after the rabbit wakes up?",
            "answer": "It walks into a meadow.",
            "event_ids": ["event_0001"],
            "evidence_frames_ms": [5_000, 8_000],
        }
    ]


def test_parse_generated_qa_rejects_unknown_provenance():
    record = _two_event_record()
    item = {
        "task": "event_understanding",
        "question": "What happens?",
        "answer": "The rabbit wakes up.",
        "event_ids": ["event_9999"],
    }

    with pytest.raises(ValueError, match="unknown event"):
        parse_generated_qa(json.dumps([item]), record)


def test_parse_generated_qa_rejects_evidence_outside_the_referenced_events():
    record = _two_event_record()
    item = {
        "task": "event_understanding",
        "question": "What happens?",
        "answer": "The rabbit wakes up.",
        "event_ids": ["event_0000"],
        "evidence_frames_ms": [4_000],
    }

    with pytest.raises(ValueError, match="outside"):
        parse_generated_qa(json.dumps([item]), record)


class _StubChat:
    max_tokens = None

    def __init__(self, text):
        self.text = text
        self.messages = None

    def complete_parsed(self, messages, *, max_tokens, parse):
        self.messages = messages
        return parse(self.text)


class _StubLLM:
    def __init__(self, text):
        self.chat = _StubChat(text)


def test_generate_qa_wraps_validated_examples_and_keeps_provenance():
    record = _two_event_record()
    text = json.dumps(
        [
            {
                "task": "causal_reasoning",
                "question": "Why does the rabbit leave its burrow?",
                "answer": "The rabbit wakes up, then walks into a meadow.",
                "event_ids": ["event_0000", "event_0001"],
                "evidence_frames_ms": [1_500],
            }
        ]
    )
    llm = _StubLLM(text)

    generated = generate_qa(record, llm, split="dev", count=1)

    assert generated["schema_version"] == "videocap-qa/v0.1"
    assert generated["split"] == "dev"
    assert generated["examples"] == [
        {
            "qa_id": "demo__generated_0000",
            "task": "causal_reasoning",
            "question": "Why does the rabbit leave its burrow?",
            "answer": "The rabbit wakes up, then walks into a meadow.",
            "provenance": {
                "event_ids": ["event_0000", "event_0001"],
                "evidence_frames_ms": [1_500],
            },
        }
    ]
    assert "<TIMELINE>" in llm.chat.messages[0]["content"]
    document = build_qa_record(record)
    document["examples"].extend(generated["examples"])
    validate_qa_record(document)


def test_qa_cli_adds_choice_examples(tmp_path, capsys):
    source = tmp_path / "annotations.jsonl"
    source.write_text(json.dumps(_two_event_record()) + "\n", encoding="utf-8")
    output = tmp_path / "qa.jsonl"

    assert (
        main(
            ["qa", str(source), "--output", str(output), "--output-root", str(tmp_path / "qa_runs")]
        )
        == 0
    )

    document = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert (
        sum(example["task"] == "temporal_grounding_choice" for example in document["examples"]) == 2
    )
    validate_qa_record(document)


def test_validate_qa_provenance_rejects_out_of_range_evidence():
    record = _two_event_record()
    document = build_qa_record(record)
    validate_qa_provenance(document, record)
    document["examples"][-1]["provenance"]["evidence_frames_ms"] = [0]

    with pytest.raises(ValueError, match="outside"):
        validate_qa_provenance(document, record)


def test_qa_cli_little_flags(tmp_path):
    source = tmp_path / "annotations.jsonl"
    source.write_text(json.dumps(_two_event_record()) + "\n", encoding="utf-8")
    output = tmp_path / "qa.jsonl"

    assert (
        main(
            [
                "qa",
                str(source),
                "--output",
                str(output),
                "--no-choices",
                "--output-root",
                str(tmp_path / "qa_runs"),
                "--run-id",
                "no-choices",
            ]
        )
        == 0
    )
    document = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert not any(e["task"] == "temporal_grounding_choice" for e in document["examples"])

    with pytest.raises(ValueError, match="generated-questions"):
        main(["qa", str(source), "--output", str(output), "--generated-questions", "0"])


def _generated(**overrides):
    item = {
        "task": "temporal_reasoning",
        "question": "What happens after the rabbit wakes up?",
        "answer": "The rabbit walks into a meadow.",
        "event_ids": ["event_0001"],
        "evidence_frames_ms": [5_500],
    }
    item.update(overrides)
    return item


def test_generated_answer_must_be_supported_by_cited_event_captions():
    record = _two_event_record()
    with pytest.raises(ValueError, match="not supported by its cited events"):
        parse_generated_qa(
            json.dumps([_generated(answer="An elephant juggles flaming swords.")]), record
        )

    # Broadening provenance to all events makes the same answer supported again.
    parsed = parse_generated_qa(
        json.dumps([_generated(event_ids=["event_0000", "event_0001"])]), record
    )
    assert parsed[0]["event_ids"] == ["event_0000", "event_0001"]


def test_generated_question_must_not_duplicate_the_temporal_template():
    record = _two_event_record()
    with pytest.raises(ValueError, match="template"):
        parse_generated_qa(
            json.dumps([_generated(question="What happens from 5000 ms to 8000 ms?")]), record
        )


def test_generated_questions_are_deduplicated_after_normalization():
    record = _two_event_record()
    first = _generated(question="What does the rabbit do at 5 seconds?")
    second = _generated(question="  what   DOES the rabbit do at 5 seconds?  ")
    with pytest.raises(ValueError, match="repeats a question"):
        parse_generated_qa(json.dumps([first, second]), record)


def test_grounding_threshold_is_a_constant_and_partial_overlap_passes():
    record = _two_event_record()
    answer = "The rabbit walks into the woods and meadow."
    source = "The rabbit walks into a meadow."
    from videocap.eval import _f1

    assert _f1(answer, source) >= QA_ANSWER_F1_MIN
    parsed = parse_generated_qa(json.dumps([_generated(answer=answer)]), record)
    assert parsed[0]["answer"] == answer


def test_qa_prompt_states_the_grounding_and_template_rules():
    from videocap.prompts import build_qa_generation_prompt

    prompt = build_qa_generation_prompt(_two_event_record(), count=3)
    assert "token overlap" in prompt
    assert "do not ask" in prompt and "template" in prompt
    assert "Write exactly 3 distinct examples." in prompt


def test_qa_quality_report_scores_answers_and_flags_duplicate_questions():
    from videocap.qa import qa_quality_report

    record = _two_event_record()
    document = build_qa_record(record)
    # Two template answers repeat the global short caption; the grounding score reflects the
    # overlap with the cited event captions, so it is low for the template questions.
    report = qa_quality_report(document, record)
    assert report["examples"] == len(document["examples"])
    assert set(report["answer_grounding_f1"]) == {e["qa_id"] for e in document["examples"]}
    all_scores = report["answer_grounding_f1"].values()
    assert all(0.0 <= score <= 1.0 for score in all_scores)

    duplicated = {**document, "examples": [*document["examples"], dict(document["examples"][0])]}
    assert qa_quality_report(duplicated, record)["duplicate_questions"] == [
        document["examples"][0]["qa_id"]
    ]


def test_qa_cli_writes_the_optional_quality_report(tmp_path):
    source = tmp_path / "annotations.jsonl"
    source.write_text(json.dumps(_two_event_record()) + "\n", encoding="utf-8")
    output = tmp_path / "qa.jsonl"
    report_path = tmp_path / "qa-report.json"

    assert (
        main(
            [
                "qa",
                str(source),
                "--output",
                str(output),
                "--report",
                str(report_path),
                "--output-root",
                str(tmp_path / "qa_runs"),
                "--run-id",
                "with-report",
            ]
        )
        == 0
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == "videocap-qa-report/v0.1"
    assert len(report["videos"]) == 1
    video = report["videos"][0]
    assert video["video_id"] == "demo"
    assert video["examples"] > 0
    assert isinstance(video["answer_grounding_f1"], dict)
    assert video["duplicate_questions"] == []
