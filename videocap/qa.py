"""Derive grounded question-answer examples from accepted VideoCap records."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from typing import Any

from videocap.adapters import ResponseParseError
from videocap.adapters.llm import LLM
from videocap.prompts import build_qa_generation_prompt
from videocap.schema import validate_record

_GLOBAL_TASKS = {
    "short": ("video_summary", "What is the overall content of the video?"),
    "main_object": (
        "action_recognition",
        "What actions does the main subject perform throughout the video?",
    ),
    "background": (
        "scene_transition",
        "How does the setting or background change throughout the video?",
    ),
    "camera": (
        "camera_understanding",
        "How do the camera shots and viewpoints change throughout the video?",
    ),
    "detailed": (
        "temporal_reasoning",
        "How do the events unfold from beginning to end?",
    ),
}

GENERATED_QA_TASKS = (
    "event_understanding",
    "temporal_reasoning",
    "causal_reasoning",
    "action_recognition",
    "scene_transition",
    "camera_understanding",
)

QA_ANSWER_F1_MIN = 0.5
"""Minimum token F1 between a generated answer and its cited source text."""

_JA_QUESTION_PREFIX = "what happens from"
"""
The evaluator's own templates ("What happens from 0 ms to 5000 ms?" and the multiple-choice
range question) already cover verbatim recitation; an LLM question that duplicates one is
rejected so the generated set adds information instead of reskinning the template.
"""


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _refinement_messages(
    record: Mapping[str, Any],
    prompt: str,
    accepted_questions: list[str],
    missing: int,
) -> list[dict[str, str]]:
    """Conversation for one follow-up request that fills gaps from rejected items."""

    existing = "\n".join(f"- {question}" for question in accepted_questions) or "- (none yet)"
    instruction = (
        f"Write exactly {missing} additional replacement question-answer examples. "
        f"Use only facts from the CAPTIONS and TIMELINE above. Do not repeat any of these "
        f"existing questions:\n{existing}\n"
        "Keep each answer short and close to the cited event captions, and cite event IDs "
        "from TIMELINE. Also fix the problems reported for the rejected items above. "
        "Return only the JSON array with the same keys: task, question, answer, event_ids, "
        "evidence_frames_ms."
    )
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "[]"},
        {"role": "user", "content": instruction},
    ]


def derive_qa(record: Mapping[str, Any], *, split: str = "unspecified") -> dict[str, Any]:
    """Create deterministic QA examples with annotation-level provenance."""

    validate_record(record)
    video_id = record["video_id"]
    all_event_ids = [event["event_id"] for event in record["events"]]
    examples: list[dict[str, Any]] = []
    for dimension, (task, question) in _GLOBAL_TASKS.items():
        examples.append(
            {
                "qa_id": f"{video_id}__global_{dimension}",
                "task": task,
                "question": question,
                "answer": record["captions"][dimension],
                "provenance": {"event_ids": all_event_ids, "evidence_frames_ms": []},
            }
        )
    for event in record["events"]:
        examples.append(
            {
                "qa_id": f"{video_id}__{event['event_id']}__understanding",
                "task": "event_understanding",
                "question": f"What happens from {event['start_ms']} ms to {event['end_ms']} ms?",
                "answer": event["caption"],
                "provenance": {
                    "event_ids": [event["event_id"]],
                    "evidence_frames_ms": event["evidence_frames_ms"],
                },
            }
        )
        examples.append(
            {
                "qa_id": f"{video_id}__{event['event_id']}__grounding",
                "task": "temporal_grounding",
                "question": f"When does this event occur: {event['caption']}",
                "answer": f"From {event['start_ms']} ms to {event['end_ms']} ms.",
                "provenance": {
                    "event_ids": [event["event_id"]],
                    "evidence_frames_ms": event["evidence_frames_ms"],
                },
            }
        )
    return {
        "schema_version": "videocap-qa/v0.1",
        "video_id": video_id,
        "split": split,
        "examples": examples,
    }


def _range_text(start_ms: int, end_ms: int) -> str:
    return f"From {start_ms} ms to {end_ms} ms."


def derive_choice_qa(record: Mapping[str, Any], *, split: str = "unspecified") -> dict[str, Any]:
    """Create temporal-grounding multiple-choice examples with boundary distractors."""

    validate_record(record)
    video_id = record["video_id"]
    boundaries = sorted(
        {event["start_ms"] for event in record["events"]}
        | {event["end_ms"] for event in record["events"]}
    )
    examples: list[dict[str, Any]] = []
    for event in record["events"]:
        correct = _range_text(event["start_ms"], event["end_ms"])
        distractors = [
            _range_text(start_ms, end_ms)
            for position, start_ms in enumerate(boundaries)
            for end_ms in boundaries[position + 1 :]
            if (start_ms, end_ms) != (event["start_ms"], event["end_ms"])
        ]
        if not distractors:
            continue
        seed = hashlib.sha256(f"{video_id}:{event['event_id']}:choice".encode()).digest()
        rng = random.Random(seed)
        choices = rng.sample(distractors, min(3, len(distractors)))
        choices.append(correct)
        rng.shuffle(choices)
        examples.append(
            {
                "qa_id": f"{video_id}__{event['event_id']}__grounding_choice",
                "task": "temporal_grounding_choice",
                "question": f"Which time range does this event occur in: {event['caption']}",
                "choices": choices,
                "answer": correct,
                "provenance": {
                    "event_ids": [event["event_id"]],
                    "evidence_frames_ms": event["evidence_frames_ms"],
                },
            }
        )
    return {
        "schema_version": "videocap-qa/v0.1",
        "video_id": video_id,
        "split": split,
        "examples": examples,
    }


def build_qa_record(
    record: Mapping[str, Any],
    *,
    split: str = "unspecified",
    include_choices: bool = True,
) -> dict[str, Any]:
    """Build a QA record containing the template examples and optional choices."""

    document = derive_qa(record, split=split)
    if include_choices:
        document["examples"].extend(derive_choice_qa(record, split=split)["examples"])
    return document


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"generated QA {label} must be a non-empty string")
    return value.strip()


def _generated_items(text: str) -> list[Any]:
    stripped = text.strip()
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start < 0 or end <= start:
        raise ResponseParseError("generated QA response must contain a JSON array")
    try:
        items = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"generated QA response is not valid JSON: {exc.msg}") from exc
    if not isinstance(items, list) or not items:
        raise ResponseParseError("generated QA response must be a non-empty JSON array")
    return items


_REJECTION_CATEGORIES = (
    ("weak_grounding", "answer not supported by cited events"),
    ("template_question", "duplicates the temporal template"),
    ("duplicate_question", "repeats a question"),
    ("invalid_shape", "must be"),
)


def rejection_category(reason: str) -> str:
    """Map a free-text rejection reason to a stable summary category."""

    lowered = reason.casefold()
    for category, marker in _REJECTION_CATEGORIES:
        if marker in lowered:
            return category
    if "unknown event" in lowered or "outside the referenced events" in lowered:
        return "invalid_shape"
    return "other"


def _answer_f1(answer: str, events: list[Mapping[str, Any]]) -> float:
    """Token F1 between a generated answer and the captions of its cited events."""

    from videocap.eval import _f1

    source_text = " ".join(event["caption"] for event in events)
    return _f1(answer, source_text)


def _parse_generated_item(
    item: Any,
    index: int,
    events: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate one generated item's structure. Raises ResponseParseError on broken shape."""

    if not isinstance(item, Mapping):
        raise ResponseParseError(f"generated QA item {index} must be an object")
    task = _require_text(item.get("task"), f"item {index} task")
    if task not in GENERATED_QA_TASKS:
        raise ResponseParseError(f"generated QA item {index} has unsupported task {task!r}")
    question = _require_text(item.get("question"), f"item {index} question")
    answer = _require_text(item.get("answer"), f"item {index} answer")
    event_ids = item.get("event_ids")
    if not isinstance(event_ids, list) or not event_ids:
        raise ResponseParseError(f"generated QA item {index} event_ids must be a non-empty array")
    clean_event_ids: list[str] = []
    for event_id in event_ids:
        if not isinstance(event_id, str) or event_id not in events:
            raise ResponseParseError(
                f"generated QA item {index} references unknown event {event_id!r}"
            )
        clean_event_ids.append(event_id)
    if len(set(clean_event_ids)) != len(clean_event_ids):
        raise ResponseParseError(f"generated QA item {index} repeats an event_id")
    cited = [events[event_id] for event_id in clean_event_ids]
    raw_frames = item.get("evidence_frames_ms", [])
    if not isinstance(raw_frames, list):
        raise ResponseParseError(f"generated QA item {index} evidence_frames_ms must be an array")
    frames: list[int] = []
    for frame in raw_frames:
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise ResponseParseError(
                f"generated QA item {index} evidence frame {frame!r} must be an integer"
            )
        if not any(event["start_ms"] <= frame <= event["end_ms"] for event in cited):
            raise ResponseParseError(
                f"generated QA item {index} evidence frame {frame} is outside the referenced events"
            )
        frames.append(frame)
    return {
        "task": task,
        "question": question,
        "answer": answer,
        "event_ids": clean_event_ids,
        "evidence_frames_ms": sorted(set(frames)),
    }


def _filter_generated_qa(
    text: str,
    record: Mapping[str, Any],
    *,
    existing_questions: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a reply and split it into accepted items and content rejections.

    Structural problems in a single item are contained to that item so the rest of
    a usable reply is kept; a reply that is not a JSON array at all raises
    ResponseParseError and is retried by the adapter.
    """

    events = {event["event_id"]: event for event in record["events"]}
    seen = set(existing_questions or ())
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, item in enumerate(_generated_items(text)):
        try:
            parsed = _parse_generated_item(item, index, events)
        except ResponseParseError as exc:
            rejected.append({"index": index, "category": "invalid_shape", "reason": str(exc)})
            continue
        normalized_question = _normalized(parsed["question"])
        if normalized_question.startswith(_JA_QUESTION_PREFIX):
            rejected.append(
                {
                    "index": index,
                    "category": "template_question",
                    "reason": "generated question duplicates the temporal template",
                }
            )
            continue
        if normalized_question in seen:
            rejected.append(
                {
                    "index": index,
                    "category": "duplicate_question",
                    "reason": "generated question repeats a question",
                }
            )
            continue
        cited = [events[event_id] for event_id in parsed["event_ids"]]
        grounded = _answer_f1(parsed["answer"], cited)
        if grounded < QA_ANSWER_F1_MIN:
            rejected.append(
                {
                    "index": index,
                    "category": "weak_grounding",
                    "reason": (
                        f"answer not supported by cited events: token F1 {grounded:.2f} "
                        f"< {QA_ANSWER_F1_MIN:.2f}"
                    ),
                }
            )
            continue
        seen.add(normalized_question)
        accepted.append(parsed)
    if not accepted and len(rejected) == len(_generated_items(text)):
        # Nothing usable at all: let the adapter ask for a corrected reply instead of
        # silently exporting zero generated examples for this video.
        reasons = "; ".join(item["reason"] for item in rejected)
        raise ResponseParseError(f"no generated QA item passed validation: {reasons}")
    return accepted, rejected


def parse_generated_qa(text: str, record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse and validate LLM-written questions; raise on any rejected item.

    This strict entry point is kept for callers that require every returned item to be
    valid. :func:`generate_qa` uses the per-item split so one bad item does not
    discard a usable batch.
    """

    events = {event["event_id"]: event for event in record["events"]}
    parsed: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for index, item in enumerate(_generated_items(text)):
        candidate = _parse_generated_item(item, index, events)
        normalized_question = _normalized(candidate["question"])
        if normalized_question.startswith(_JA_QUESTION_PREFIX):
            raise ValueError(f"generated QA item {index} duplicates the temporal template question")
        if normalized_question in seen_questions:
            raise ValueError(f"generated QA item {index} repeats a question")
        seen_questions.add(normalized_question)
        cited = [events[event_id] for event_id in candidate["event_ids"]]
        grounded = _answer_f1(candidate["answer"], cited)
        if grounded < QA_ANSWER_F1_MIN:
            raise ValueError(
                f"generated QA item {index} answer is not supported by its cited events: "
                f"token F1 {grounded:.2f} < {QA_ANSWER_F1_MIN:.2f}"
            )
        parsed.append(candidate)
    return parsed


def validate_qa_provenance(document: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    """Check that every QA example cites known events and in-range evidence frames."""

    events = {event["event_id"]: event for event in record["events"]}
    for index, example in enumerate(document["examples"]):
        provenance = example["provenance"]
        cited_event_ids = provenance["event_ids"]
        for event_id in cited_event_ids:
            if event_id not in events:
                raise ValueError(f"QA example {index} references unknown event {event_id!r}")
        cited = [events[event_id] for event_id in cited_event_ids]
        for frame in provenance["evidence_frames_ms"]:
            if not any(event["start_ms"] <= frame <= event["end_ms"] for event in cited):
                raise ValueError(
                    f"QA example {index} evidence frame {frame} is outside its referenced events"
                )


def qa_quality_report(document: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Return per-example grounding scores and duplicate counts for a QA document."""

    events = {event["event_id"]: event for event in record["events"]}
    scores: dict[str, float] = {}
    seen_questions: dict[str, str] = {}
    duplicates: list[str] = []
    for example in document["examples"]:
        qa_id = example["qa_id"]
        cited = [events[event_id] for event_id in example["provenance"]["event_ids"]]
        scores[qa_id] = round(_answer_f1(example["answer"], cited), 4)
        key = _normalized(example["question"])
        if key in seen_questions:
            duplicates.append(qa_id)
        else:
            seen_questions[key] = qa_id
    rejected = document.get("rejected", [])
    rejected_by_reason: dict[str, int] = {}
    for item in rejected:
        category = str(item.get("category") or rejection_category(str(item.get("reason", ""))))
        rejected_by_reason[category] = rejected_by_reason.get(category, 0) + 1
    return {
        "examples": len(document["examples"]),
        "answer_grounding_f1": scores,
        "duplicate_questions": duplicates,
        "rejected_total": len(rejected),
        "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
    }


def _qa_example(record: Mapping[str, Any], item: Mapping[str, Any], index: int) -> dict[str, Any]:
    return {
        "qa_id": f"{record['video_id']}__generated_{index:04d}",
        "task": item["task"],
        "question": item["question"],
        "answer": item["answer"],
        "provenance": {
            "event_ids": item["event_ids"],
            "evidence_frames_ms": item["evidence_frames_ms"],
        },
    }


def generate_qa(
    record: Mapping[str, Any],
    llm: LLM,
    *,
    split: str = "unspecified",
    count: int = 4,
) -> dict[str, Any]:
    """Ask an LLM for grounded short-answer questions and validate their provenance.

    A reply with a broken JSON array is retried by the adapter. Items that are
    individually malformed or fail the content checks (template/duplicate question or
    weak lexical grounding) are dropped rather than failing the video; if nothing
    usable remains the adapter receives a corrective retry. When validation drops
    some items, one refinement request asks for the missing number, up to
    ``chat.max_parse_retries`` times, and anything still missing is left out. The
    returned record only contains regular QA fields; dropped items and their reasons
    are kept in the optional ``rejected`` list only when non-empty.
    """

    validate_record(record)
    if count < 1:
        raise ValueError("count must be positive")
    prompt = build_qa_generation_prompt(record, count=count)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    existing: set[str] = set()

    def parse_reply(text: str) -> None:
        items, bad = _filter_generated_qa(text, record, existing_questions=existing)
        accepted.extend(items)
        rejected.extend(bad)
        existing.update(_normalized(item["question"]) for item in items)

    llm.chat.complete_parsed(
        [{"role": "user", "content": prompt}],
        max_tokens=llm.chat.max_tokens,
        parse=parse_reply,
    )

    refinement_rounds = getattr(llm.chat, "max_parse_retries", 0)
    for _ in range(refinement_rounds):
        missing = count - len(accepted)
        if missing <= 0 or not rejected:
            break
        messages = _refinement_messages(
            record, prompt, [item["question"] for item in accepted], missing
        )
        try:
            llm.chat.complete_parsed(
                messages,
                max_tokens=llm.chat.max_tokens,
                parse=parse_reply,
            )
        except ResponseParseError:
            break

    examples = [_qa_example(record, item, index) for index, item in enumerate(accepted[:count])]
    document: dict[str, Any] = {
        "schema_version": "videocap-qa/v0.1",
        "video_id": record["video_id"],
        "split": split,
        "examples": examples,
    }
    if rejected:
        document["rejected"] = rejected
    return document


__all__ = [
    "GENERATED_QA_TASKS",
    "build_qa_record",
    "derive_choice_qa",
    "derive_qa",
    "generate_qa",
    "parse_generated_qa",
    "qa_quality_report",
    "rejection_category",
    "validate_qa_provenance",
]
