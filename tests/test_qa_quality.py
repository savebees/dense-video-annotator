import json
from types import SimpleNamespace

import pytest
from test_qa import _generated, _two_event_record

from videocap.adapters import ChatClient
from videocap.qa import generate_qa, parse_generated_qa, qa_quality_report
from videocap.schema import validate_qa_record


class _Client:
    """Real ChatClient with a scripted transport so retry semantics are exercised."""

    def __init__(self, replies, *, max_tokens=6000, max_parse_retries=2):
        self.replies = list(replies)
        self.messages_seen = []
        self.budgets = []
        self.max_tokens = max_tokens
        self.max_parse_retries = max_parse_retries
        self.model = "stub-model"
        self.extra_body = {}
        self.create_calls = 0

        client = self

        class _Completions:
            def create(self, **kwargs):
                client.create_calls += 1
                client.budgets.append(kwargs.get("max_tokens"))
                client.messages_seen.append(list(kwargs["messages"]))
                content = client.replies.pop(0)
                message = SimpleNamespace(content=content)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        self.client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    # Use the production implementation of complete_complete_parsed.
    complete = ChatClient.complete
    complete_parsed = ChatClient.complete_parsed

    @property
    def calls(self):
        return self.budgets


class _LLM:
    def __init__(self, chat):
        self.chat = chat


def _reply(*items):
    return json.dumps(list(items))


def test_one_bad_item_is_dropped_instead_of_failing_the_batch():
    record = _two_event_record()
    good = _generated(question="What does the rabbit do after waking up?")
    bad_answer = _generated(
        question="Where does the rabbit sleep?", answer="An elephant juggles swords."
    )
    template = _generated(question="What happens from 5000 ms to 8000 ms?")
    duplicate = _generated(question="  WHAT does the rabbit do after waking up?  ")
    chat = _Client([_reply(good, bad_answer, template, duplicate)], max_parse_retries=0)
    llm = _LLM(chat)

    document = generate_qa(record, llm, count=4)

    assert len(chat.calls) == 1
    assert [example["question"] for example in document["examples"]] == [good["question"]]
    assert len(document["rejected"]) == 3
    reasons = " | ".join(item["reason"] for item in document["rejected"])
    assert "token F1" in reasons
    assert "temporal template" in reasons
    assert "repeats a question" in reasons
    assembled = {
        "schema_version": "videocap-qa/v0.1",
        "video_id": "demo",
        "split": "unspecified",
        "examples": document["examples"] * 6,
        "rejected": document["rejected"],
    }
    validate_qa_record(assembled)


def test_refinement_round_trips_the_missing_count_and_keeps_new_items():
    record = _two_event_record()
    good = _generated(question="What does the rabbit do after waking up?")
    bad = _generated(question="Where does it end up?", answer="Elephants juggle swords.")
    replacement_a = _generated(question="Which animal walks into the meadow?")
    replacement_b = _generated(
        question="What does the rabbit do when it enters the meadow?",
        answer="The rabbit walks into a meadow.",
    )
    chat = _Client(
        [_reply(good, bad), _reply(replacement_a, replacement_b)],
        max_parse_retries=2,
    )

    document = generate_qa(record, _LLM(chat), count=3)

    assert len(chat.calls) == 2
    assert chat.budgets == [6000, 6000]
    instruction = chat.messages_seen[1][-1]["content"]
    assert "Write exactly 2 additional replacement" in instruction
    assert good["question"] in instruction
    questions = [example["question"] for example in document["examples"]]
    assert questions == [
        good["question"],
        replacement_a["question"],
        replacement_b["question"],
    ]
    assert [example["qa_id"] for example in document["examples"]] == [
        "demo__generated_0000",
        "demo__generated_0001",
        "demo__generated_0002",
    ]
    # Only the original bad item is recorded as rejected; replacements passed.
    assert len(document["rejected"]) == 1


def test_refinement_is_bounded_by_max_parse_retries_and_can_return_fewer_items():
    record = _two_event_record()
    good = _generated(question="What does the rabbit do after waking up?")
    bad = _generated(question="Where does it go?", answer="Elephants juggle.")
    chat = _Client(
        [_reply(good, bad), _reply(bad), _reply(bad), _reply(bad)],
        max_parse_retries=1,
    )

    document = generate_qa(record, _LLM(chat), count=4)

    # One initial request that still returned a usable item, then one refinement round;
    # the second refinement returned only a rejected duplicate and exhausted the retry.
    assert len(chat.calls) == 3
    assert [example["question"] for example in document["examples"]] == [good["question"]]
    assert document["rejected"] == [
        {
            "index": 1,
            "category": "weak_grounding",
            "reason": "answer not supported by cited events: token F1 0.00 < 0.50",
        }
    ]


def test_all_rejected_reply_is_sent_back_with_corrective_feedback():
    record = _two_event_record()
    bad = _generated(question="Where does it go?", answer="Elephants juggle.")
    good = _generated(question="What does the rabbit do after waking up?")
    chat = _Client([_reply(bad), _reply(good)], max_parse_retries=2)
    document = generate_qa(record, _LLM(chat), count=1)

    assert len(chat.messages_seen) == 2
    assert chat.messages_seen[1][-1]["role"] == "user"
    assert "could not be parsed" in chat.messages_seen[1][-1]["content"]
    assert [example["qa_id"] for example in document["examples"]] == ["demo__generated_0000"]


def test_non_json_reply_is_a_parse_error_that_the_adapter_retries():
    record = _two_event_record()
    chat = _Client(["not json at all", _reply(_generated())], max_parse_retries=1)

    document = generate_qa(record, _LLM(chat), count=1)

    assert len(document["examples"]) == 1


def test_item_level_structural_problems_are_filtered_not_retried():
    record = _two_event_record()
    valid = _generated()
    unknown_event = _generated(event_ids=["event_9999"], question="Where is it?")
    bad_frames = _generated(evidence_frames_ms=[1], question="Which time?")
    chat = _Client([_reply(valid, unknown_event, bad_frames)], max_parse_retries=2)

    document = generate_qa(record, _LLM(chat), count=1)

    assert len(chat.calls) == 1
    assert len(document["examples"]) == 1
    # Each refinement kept one rejected item; the export lists every dropped item (2).
    assert len(document["rejected"]) == 2


def test_rejected_list_is_absent_when_everything_passed():
    record = _two_event_record()
    document = generate_qa(
        record, _LLM(_Client([_reply(_generated())], max_parse_retries=0)), count=1
    )
    assert "rejected" not in document


def test_strict_parser_still_raises_for_each_quality_rule():
    record = _two_event_record()
    with pytest.raises(ValueError, match="not supported"):
        parse_generated_qa(_reply(_generated(answer="Elephants juggle flaming swords.")), record)
    with pytest.raises(ValueError, match="template"):
        parse_generated_qa(
            _reply(_generated(question="What happens from 5000 ms to 8000 ms?")), record
        )
    with pytest.raises(ValueError, match="repeats a question"):
        parse_generated_qa(
            _reply(
                _generated(question="Where does it go?"),
                _generated(question=" where   does it Go? "),
            ),
            record,
        )


def test_quality_report_flags_duplicates_in_an_assembled_document():
    record = _two_event_record()
    document = generate_qa(
        record, _LLM(_Client([_reply(_generated())], max_parse_retries=0)), count=1
    )
    doubled = dict(document, examples=[*document["examples"], dict(document["examples"][0])])
    report = qa_quality_report(doubled, record)
    assert report["duplicate_questions"] == [document["examples"][0]["qa_id"]]


def test_quality_report_summarizes_rejected_items_by_reason():
    from videocap.qa import rejection_category

    record = _two_event_record()
    good = _generated(question="What does the rabbit do after waking up?")
    bad_answer = _generated(question="Where?", answer="Elephants juggle swords.")
    template = _generated(question="What happens from 5000 ms to 8000 ms?")
    duplicate = _generated(question="What does the rabbit do after waking up?")
    unknown_event = _generated(question="Who?", event_ids=["missing_event"])
    chat = _Client(
        [_reply(good, bad_answer, template, duplicate, unknown_event)], max_parse_retries=0
    )

    document = generate_qa(record, _LLM(chat), count=1)
    report = qa_quality_report(document, record)

    assert report["rejected_total"] == 4
    assert report["rejected_by_reason"] == {
        "duplicate_question": 1,
        "invalid_shape": 1,
        "template_question": 1,
        "weak_grounding": 1,
    }
    # Each category is stored explicitly, so reports do not have to re-parse free text.
    assert [item["category"] for item in document["rejected"]] == [
        "weak_grounding",
        "template_question",
        "duplicate_question",
        "invalid_shape",
    ]
    assert rejection_category("some future wording") == "other"


def test_quality_report_without_rejections_reports_zero_and_empty_breakdown():
    record = _two_event_record()
    document = generate_qa(
        record, _LLM(_Client([_reply(_generated())], max_parse_retries=0)), count=1
    )
    report = qa_quality_report(document, record)
    assert report["rejected_total"] == 0
    assert report["rejected_by_reason"] == {}
