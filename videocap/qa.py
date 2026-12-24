"""Derive grounded question-answer examples from accepted VideoCap records."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from typing import Any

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
        raise ValueError("generated QA response must contain a JSON array")
    try:
        items = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"generated QA response is not valid JSON: {exc.msg}") from exc
    if not isinstance(items, list) or not items:
        raise ValueError("generated QA response must be a non-empty JSON array")
    return items


def _answer_f1(answer: str, events: list[Mapping[str, Any]]) -> float:
    """Token F1 between a generated answer and the captions of its cited events."""

    from videocap.eval import _f1

    source_text = " ".join(event["caption"] for event in events)
    return _f1(answer, source_text)


def parse_generated_qa(text: str, record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse and validate LLM-written questions against the source annotation."""

    events = {event["event_id"]: event for event in record["events"]}
    parsed: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for index, item in enumerate(_generated_items(text)):
        if not isinstance(item, Mapping):
            raise ValueError(f"generated QA item {index} must be an object")
        task = _require_text(item.get("task"), f"item {index} task")
        if task not in GENERATED_QA_TASKS:
            raise ValueError(f"generated QA item {index} has unsupported task {task!r}")
        question = _require_text(item.get("question"), f"item {index} question")
        answer = _require_text(item.get("answer"), f"item {index} answer")
        event_ids = item.get("event_ids")
        if not isinstance(event_ids, list) or not event_ids:
            raise ValueError(f"generated QA item {index} event_ids must be a non-empty array")
        clean_event_ids: list[str] = []
        for event_id in event_ids:
            if not isinstance(event_id, str) or event_id not in events:
                raise ValueError(f"generated QA item {index} references unknown event {event_id!r}")
            clean_event_ids.append(event_id)
        if len(set(clean_event_ids)) != len(clean_event_ids):
            raise ValueError(f"generated QA item {index} repeats an event_id")
        cited = [events[event_id] for event_id in clean_event_ids]
        raw_frames = item.get("evidence_frames_ms", [])
        if not isinstance(raw_frames, list):
            raise ValueError(f"generated QA item {index} evidence_frames_ms must be an array")
        frames: list[int] = []
        for frame in raw_frames:
            if isinstance(frame, bool) or not isinstance(frame, int):
                raise ValueError(
                    f"generated QA item {index} evidence frame {frame!r} must be an integer"
                )
            if not any(event["start_ms"] <= frame <= event["end_ms"] for event in cited):
                raise ValueError(
                    f"generated QA item {index} evidence frame {frame} is outside "
                    "the referenced events"
                )
            frames.append(frame)
        normalized_question = _normalized(question)
        if normalized_question.startswith(_JA_QUESTION_PREFIX):
            raise ValueError(f"generated QA item {index} duplicates the temporal template question")
        if normalized_question in seen_questions:
            raise ValueError(f"generated QA item {index} repeats a question")
        seen_questions.add(normalized_question)
        grounded = _answer_f1(answer, cited)
        if grounded < QA_ANSWER_F1_MIN:
            raise ValueError(
                f"generated QA item {index} answer is not supported by its cited events: "
                f"token F1 {grounded:.2f} < {QA_ANSWER_F1_MIN:.2f}"
            )
        parsed.append(
            {
                "task": task,
                "question": question,
                "answer": answer,
                "event_ids": clean_event_ids,
                "evidence_frames_ms": sorted(set(frames)),
            }
        )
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
    return {
        "examples": len(document["examples"]),
        "answer_grounding_f1": scores,
        "duplicate_questions": duplicates,
    }


def generate_qa(
    record: Mapping[str, Any],
    llm: LLM,
    *,
    split: str = "unspecified",
    count: int = 4,
) -> dict[str, Any]:
    """Ask an LLM for grounded short-answer questions and validate their provenance."""

    validate_record(record)
    prompt = build_qa_generation_prompt(record, count=count)
    parsed = llm.chat.complete_parsed(
        [{"role": "user", "content": prompt}],
        max_tokens=llm.chat.max_tokens,
        parse=lambda text: parse_generated_qa(text, record),
    )
    examples: list[dict[str, Any]] = []
    for index, item in enumerate(parsed):
        examples.append(
            {
                "qa_id": f"{record['video_id']}__generated_{index:04d}",
                "task": item["task"],
                "question": item["question"],
                "answer": item["answer"],
                "provenance": {
                    "event_ids": item["event_ids"],
                    "evidence_frames_ms": item["evidence_frames_ms"],
                },
            }
        )
    return {
        "schema_version": "videocap-qa/v0.1",
        "video_id": record["video_id"],
        "split": split,
        "examples": examples,
    }


__all__ = [
    "GENERATED_QA_TASKS",
    "build_qa_record",
    "derive_choice_qa",
    "derive_qa",
    "generate_qa",
    "parse_generated_qa",
    "qa_quality_report",
    "validate_qa_provenance",
]
