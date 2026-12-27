"""Optional LLM review of QA answers against their cited event captions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from videocap.adapters import ResponseParseError
from videocap.adapters.llm import LLM

REVIEW_VERDICTS = ("supported", "unsupported", "uncertain")

REVIEW_PROMPT = """You are checking whether short-answer QA pairs are supported by the
cited video event captions. Judge only against the evidence given for each item; do not use
outside knowledge.

{items}

Reply with one JSON array and nothing else, one object per item in the same order, each with
exactly these keys: qa_id, verdict, reason.
verdict must be "supported", "unsupported", or "uncertain"; reason is one short sentence.
Use "supported" only when the answer's claims follow from the item's evidence, including any
number, order, or negation it states. Use "unsupported" when it contradicts or invents a claim,
and "uncertain" when the evidence is insufficient to decide."""


def _item_block(example: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    events = {event["event_id"]: event for event in record["events"]}
    cited_ids = example["provenance"]["event_ids"]
    evidence = "\n".join(
        f"[{index}] {events[event_id]['caption']}" for index, event_id in enumerate(cited_ids)
    )
    return (
        f"<ITEM qa_id={json.dumps(example['qa_id'], ensure_ascii=False)}>\n"
        f"<QUESTION>\n{example['question']}\n</QUESTION>\n"
        f"<ANSWER>\n{example['answer']}\n</ANSWER>\n"
        f"<EVIDENCE>\n{evidence}\n</EVIDENCE>\n"
        f"</ITEM>"
    )


def _review_prompt(examples: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> str:
    return REVIEW_PROMPT.format(
        items="\n\n".join(_item_block(example, record) for example in examples)
    )


def _parse_object(payload: Any) -> dict[str, str]:
    if not isinstance(payload, Mapping):
        raise ResponseParseError("review response must be a JSON object")
    verdict = payload.get("verdict")
    if verdict not in REVIEW_VERDICTS:
        raise ResponseParseError(f"review verdict must be one of {REVIEW_VERDICTS}")
    reason = payload.get("reason", "")
    if not isinstance(reason, str) or not reason.strip():
        raise ResponseParseError("review reason must be a non-empty string")
    return {"verdict": verdict, "reason": reason.strip()}


def parse_review(text: str) -> dict[str, str]:
    """Parse the reviewer's JSON object, tolerating surrounding prose or code fences."""

    stripped = text.strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        raise ResponseParseError("review response must contain a JSON object")
    try:
        payload = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"review response is not valid JSON: {exc.msg}") from exc
    return _parse_object(payload)


def parse_review_batch(text: str, expected_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    """Parse a JSON array of per-item verdicts; every expected qa_id must appear once."""

    stripped = text.strip()
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start < 0 or end <= start:
        raise ResponseParseError("batch review response must contain a JSON array")
    try:
        payload = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"batch review response is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, list):
        raise ResponseParseError("batch review response must be a JSON array")
    expected = set(expected_ids)
    results: dict[str, dict[str, str]] = {}
    for item in payload:
        if not isinstance(item, Mapping):
            raise ResponseParseError("batch review entry must be an object")
        qa_id = item.get("qa_id")
        if not isinstance(qa_id, str) or qa_id not in expected:
            raise ResponseParseError(f"batch review returned unknown qa_id {qa_id!r}")
        if qa_id in results:
            raise ResponseParseError(f"batch review repeated qa_id {qa_id!r}")
        results[qa_id] = _parse_object(item)
    missing = [qa_id for qa_id in expected_ids if qa_id not in results]
    if missing:
        raise ResponseParseError(f"batch review omitted qa_ids {missing}")
    return results


def _with_model(
    entries: Mapping[str, Mapping[str, str]], model: str | None
) -> dict[str, dict[str, Any]]:
    return {
        qa_id: {"verdict": entry["verdict"], "reason": entry["reason"], "model": model}
        for qa_id, entry in entries.items()
    }


def review_examples(
    examples: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    llm: LLM,
    *,
    model_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Review all QA examples of one video with a single reviewer request."""

    if not examples:
        return {}
    prompt = _review_prompt(examples, record)
    expected_ids = [str(example["qa_id"]) for example in examples]
    parsed = llm.chat.complete_parsed(
        [{"role": "user", "content": prompt}],
        max_tokens=llm.chat.max_tokens,
        parse=lambda text: parse_review_batch(text, expected_ids),
    )
    model = model_name or getattr(llm.chat, "model", None)
    return _with_model(parsed, model)


def review_missing_examples(
    examples: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    llm: LLM,
    already_reviewed: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Review only examples without a saved verdict; previously saved ones are kept as-is."""

    pending = [example for example in examples if example["qa_id"] not in already_reviewed]
    return review_examples(pending, record, llm) if pending else {}


def summarize_reviews(
    videos: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Count verdicts per video_id and per reviewer model across a QA report."""

    by_video: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    for video in videos:
        reviews = video.get("reviews") or {}
        counts = {verdict: 0 for verdict in REVIEW_VERDICTS}
        for review in reviews.values():
            verdict = review.get("verdict")
            if verdict in counts:
                counts[verdict] += 1
            model = str(review.get("model") or "unknown")
            model_counts = by_model.setdefault(model, {v: 0 for v in REVIEW_VERDICTS})
            if verdict in model_counts:
                model_counts[verdict] += 1
        by_video[str(video["video_id"])] = counts
    return {"by_video": by_video, "by_model": by_model}


__all__ = [
    "REVIEW_PROMPT",
    "REVIEW_VERDICTS",
    "parse_review",
    "parse_review_batch",
    "review_examples",
    "review_missing_examples",
    "summarize_reviews",
]
