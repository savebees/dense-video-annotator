"""Optional LLM review of QA answers against their cited event captions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from videocap.adapters import ResponseParseError
from videocap.adapters.llm import LLM

REVIEW_VERDICTS = ("supported", "unsupported", "uncertain")

REVIEW_PROMPT = """You are checking whether a short-answer QA pair is supported by the cited
video event captions. Judge only against the evidence below; do not use outside knowledge.

<QUESTION>
{question}
</QUESTION>
<ANSWER>
{answer}
</ANSWER>
<EVIDENCE>
{evidence}
</EVIDENCE>

Respond with one JSON object and nothing else:
{{"verdict": "supported" | "unsupported" | "uncertain", "reason": "one short sentence"}}
Use "supported" only when the answer's claims follow from the evidence, including any number,
order, or negation it states. Use "unsupported" when it contradicts or invents a claim, and
"uncertain" when the evidence is insufficient to decide."""


def _review_prompt(question: str, answer: str, evidence: Sequence[str]) -> str:
    return REVIEW_PROMPT.format(
        question=question,
        answer=answer,
        evidence="\n".join(f"[{index}] {caption}" for index, caption in enumerate(evidence)),
    )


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
    if not isinstance(payload, Mapping):
        raise ResponseParseError("review response must be a JSON object")
    verdict = payload.get("verdict")
    if verdict not in REVIEW_VERDICTS:
        raise ResponseParseError(f"review verdict must be one of {REVIEW_VERDICTS}")
    reason = payload.get("reason", "")
    if not isinstance(reason, str) or not reason.strip():
        raise ResponseParseError("review reason must be a non-empty string")
    return {"verdict": verdict, "reason": reason.strip()}


def review_qa_example(
    example: Mapping[str, Any],
    record: Mapping[str, Any],
    llm: LLM,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Ask an LLM whether ``answer`` is supported by the captions of its cited events."""

    events = {event["event_id"]: event for event in record["events"]}
    cited_ids = example["provenance"]["event_ids"]
    evidence = [events[event_id]["caption"] for event_id in cited_ids]
    prompt = _review_prompt(example["question"], example["answer"], evidence)
    parsed = llm.chat.complete_parsed(
        [{"role": "user", "content": prompt}],
        max_tokens=llm.chat.max_tokens,
        parse=parse_review,
    )
    chat = llm.chat
    return {
        "verdict": parsed["verdict"],
        "reason": parsed["reason"],
        "model": model_name or getattr(chat, "model", None),
    }


def review_examples(
    examples: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    llm: LLM,
) -> dict[str, dict[str, Any]]:
    """Review every example in one QA record, returning results by ``qa_id``."""

    return {example["qa_id"]: review_qa_example(example, record, llm) for example in examples}


__all__ = [
    "REVIEW_PROMPT",
    "REVIEW_VERDICTS",
    "parse_review",
    "review_examples",
    "review_qa_example",
]
