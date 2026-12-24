"""Prompt for generating grounded short-answer QA from an annotation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from videocap.structured import DIMENSIONS

QA_GENERATION_PROMPT = """Write grounded short-answer video question-answer examples from the
VideoCap annotation below.

Use only facts stated in CAPTIONS and TIMELINE. Never invent objects, actions, counts, or
timestamps. Questions should require temporal reasoning, causal reasoning, action ordering,
scene or camera understanding, or synthesis across events; do not simply ask for an event
caption and do not ask "What happens from START to END ms?" style template questions. Keep every
answer short and literal: one sentence or one exact time range. Keep the answer wording close to
the cited event captions (they are checked for token overlap) while restating the fact in
response to the question; do not paraphrase it away or answer with a bare pronoun.

For each example:
- task: one of event_understanding, temporal_reasoning, causal_reasoning, action_recognition,
  scene_transition, camera_understanding
- question: a clear English question
- answer: a short English answer grounded in the documents
- event_ids: one or more ids copied from TIMELINE that support the question and answer
- evidence_frames_ms: 0 to 4 integer timestamps inside the referenced events

Write exactly {count} distinct examples.

<CAPTIONS>
{captions}
</CAPTIONS>

<TIMELINE>
{timeline}
</TIMELINE>

Return only a JSON array, with no Markdown fence or explanation. Every item must use exactly
these keys:
[{{"task": "event_understanding", "question": "...", "answer": "...", "event_ids": ["event_0000"],
  "evidence_frames_ms": [0, 1000]}}]
"""


def _one_line(text: str) -> str:
    return " ".join(text.split())


def build_qa_generation_prompt(record: Mapping[str, Any], *, count: int = 4) -> str:
    if count < 1:
        raise ValueError("question count must be positive")
    captions = "\n".join(f"[{name}] {_one_line(record['captions'][name])}" for name in DIMENSIONS)
    timeline = "\n".join(
        f"[{event['event_id']}] {event['start_ms']} ms - {event['end_ms']} ms "
        f"(evidence: {', '.join(str(frame) for frame in event['evidence_frames_ms'])}): "
        f"{_one_line(event['caption'])}"
        for event in record["events"]
    )
    return QA_GENERATION_PROMPT.format(
        count=count,
        captions=captions,
        timeline=timeline,
    )


__all__ = ["QA_GENERATION_PROMPT", "build_qa_generation_prompt"]
