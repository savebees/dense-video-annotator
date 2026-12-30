"""Sentence-level claim checks grounded in cited annotation evidence.

The verdicts are evidence-relative predictions produced by an optional LLM reviewer, not
ground-truth labels. A claim is never silently discarded when it fails a check; it is
recorded with its verdict, reason and the exact evidence text used by the reviewer.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from videocap.adapters import ResponseParseError

FACTUALITY_VERDICTS = ("supported", "contradicted", "unverifiable")
FACTUALITY_SCHEMA = "videocap-factuality/v0.1"

FACTUALITY_PROMPT = """You are checking factual claims in a short answer against only the
evidence supplied for that answer. The evidence is the cited video event captions; it may not
cover everything visible in the video.

{items}

Judge every claim independently. Do not use outside knowledge, do not reward fluent wording,
and do not infer facts from general video conventions.
Reply with one JSON array and nothing else, with one object per item in order. Each object has
exactly these keys: qa_id, verdict, reason.
verdict must be one of: supported, contradicted, unverifiable.
- supported: the claim follows directly from the evidence, including numbers, order and negation.
- contradicted: the evidence explicitly says the claim is false or incompatible with it.
- unverifiable: the evidence does not establish whether the claim is true. Absence of evidence
  is not proof that the claim is false (that is unverifiable), and assumed/external facts are
  not evidence.
reason is one short sentence naming the specific evidence. Composite answers may contain more
than one claim; return the verdict for the answer as a whole and explain the weakest claim if
they differ."""

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])(?:\s+|(?=[\u3040-\u30ff\u3400-\u9fff]))")


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-like claims while preserving their original order."""

    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    text = " ".join(answer.split())
    if not text:
        return []
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]


def _cited_evidence(example: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict[str, Any]]:
    events = {event["event_id"]: event for event in record["events"]}
    cited_ids = example["provenance"]["event_ids"]
    return [
        {
            "event_id": event_id,
            "start_ms": events[event_id]["start_ms"],
            "end_ms": events[event_id]["end_ms"],
            "caption": events[event_id]["caption"],
        }
        for event_id in cited_ids
    ]


def _item_block(example: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    evidence = "\n".join(
        f"[{item['event_id']}] {item['caption']}" for item in _cited_evidence(example, record)
    )
    return (
        f"<ITEM qa_id={json.dumps(example['qa_id'], ensure_ascii=False)}>\n"
        f"<QUESTION>\n{example['question']}\n</QUESTION>\n"
        f"<ANSWER>\n{example['answer']}\n</ANSWER>\n"
        f"<EVIDENCE>\n{evidence}\n</EVIDENCE>\n"
        f"</ITEM>"
    )


def factuality_prompt(examples: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> str:
    return FACTUALITY_PROMPT.format(
        items="\n\n".join(_item_block(example, record) for example in examples)
    )


def _parse_verdict(payload: Any) -> dict[str, str]:
    if not isinstance(payload, Mapping):
        raise ResponseParseError("factuality response must be a JSON object")
    verdict = payload.get("verdict")
    if verdict not in FACTUALITY_VERDICTS:
        raise ResponseParseError(f"factuality verdict must be one of {FACTUALITY_VERDICTS}")
    reason = payload.get("reason", "")
    if not isinstance(reason, str) or not reason.strip():
        raise ResponseParseError("factuality reason must be a non-empty string")
    return {"verdict": verdict, "reason": reason.strip()}


def parse_factuality_batch(text: str, expected_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    """Parse one array of per-example verdicts, requiring every qa_id exactly once."""

    stripped = text.strip()
    start, end = stripped.find("["), stripped.rfind("]")
    if start < 0 or end <= start:
        raise ResponseParseError("factuality response must contain a JSON array")
    try:
        payload = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"factuality response is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, list):
        raise ResponseParseError("factuality response must be a JSON array")
    expected = set(expected_ids)
    results: dict[str, dict[str, str]] = {}
    for item in payload:
        if not isinstance(item, Mapping):
            raise ResponseParseError("factuality entry must be an object")
        qa_id = item.get("qa_id")
        if not isinstance(qa_id, str) or qa_id not in expected:
            raise ResponseParseError(f"factuality returned unknown qa_id {qa_id!r}")
        if qa_id in results:
            raise ResponseParseError(f"factuality repeated qa_id {qa_id!r}")
        results[qa_id] = _parse_verdict(item)
    missing = [qa_id for qa_id in expected_ids if qa_id not in results]
    if missing:
        raise ResponseParseError(f"factuality omitted qa_ids {missing}")
    return results


def _evidence_sha256(evidence: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(evidence, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def review_factuality(
    examples: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    llm: Any,
    *,
    model_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Check answer claims against cited event captions only; one request per video.

    ``contradicted``/``unverifiable`` are evidence-relative verdicts and never cause an example
    to be removed. ``model`` is the configured LLM id; ``evidence_sha256`` identifies the exact
    cited event text so later annotation revisions make the old judgment visibly stale.
    """

    if not examples:
        return {}
    expected_ids = [str(example["qa_id"]) for example in examples]
    prompt = factuality_prompt(examples, record)
    parsed = llm.chat.complete_parsed(
        [{"role": "user", "content": prompt}],
        max_tokens=llm.chat.max_tokens,
        parse=lambda text: parse_factuality_batch(text, expected_ids),
    )
    model = model_name or getattr(llm.chat, "model", None)
    outputs: dict[str, dict[str, Any]] = {}
    for example in examples:
        qa_id = str(example["qa_id"])
        verdict = parsed[qa_id]
        evidence = _cited_evidence(example, record)
        outputs[qa_id] = {
            "verdict": verdict["verdict"],
            "reason": verdict["reason"],
            "model": model,
            "claims": split_claims(str(example["answer"])),
            "evidence_event_ids": list(example["provenance"]["event_ids"]),
            "evidence": [item["caption"] for item in evidence],
            "evidence_sha256": _evidence_sha256(
                {"video_id": record.get("video_id"), "events": evidence}
            ),
        }
    return outputs


def summarize_claims(records: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic counts for factuality checks (per verdict and evidence item)."""

    entries: list[Mapping[str, Any]] = []
    if isinstance(records, Mapping):
        videos = records.get("videos")
        if isinstance(videos, list):
            for video in videos:
                for entry in (video.get("factuality") or {}).values():
                    entries.append(entry)
        else:
            entries = [entry for entry in records.values() if isinstance(entry, Mapping)]
    else:
        for item in records:
            if not isinstance(item, Mapping):
                continue
            if "verdict" in item:
                entries.append(item)
            else:
                entries.extend(entry for entry in item.values() if isinstance(entry, Mapping))
    counts = {verdict: 0 for verdict in FACTUALITY_VERDICTS}
    claims = 0
    for entry in entries:
        verdict = entry.get("verdict")
        if verdict in counts:
            counts[verdict] += 1
        claims += len(entry.get("claims") or [])
    total = sum(counts.values())
    return {
        "answers": total,
        "claims": claims,
        "supported": counts["supported"],
        "contradicted": counts["contradicted"],
        "unverifiable": counts["unverifiable"],
        "factuality": counts["supported"] / total if total else None,
    }


def load_factuality(path: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load ``videocap-factuality/v0.1`` JSONL or a QA report with ``factuality`` entries.

    Return ``{video_id: {qa_id: verdict}}``. JSONL lines from several videos may be mixed;
    duplicate qa_ids within one video are rejected rather than silently overwritten.
    """

    source = Path(path).expanduser()
    if source.is_dir():
        raise ValueError(f"expected a factuality JSONL or QA report file, got directory: {source}")
    documents: list[Mapping[str, Any]] = []
    if source.suffix.lower() == ".jsonl":
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid factuality JSON at {source}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(item, Mapping):
                raise ValueError(f"factuality record at {source}:{line_number} must be an object")
            documents.append(item)
    else:
        loaded = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError("factuality report must be a JSON object")
        documents.append(loaded)
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for document in documents:
        if document.get("schema_version") == FACTUALITY_SCHEMA:
            video_id = str(document.get("video_id", ""))
            if not video_id:
                raise ValueError("factuality record needs video_id")
            bucket = output.setdefault(video_id, {})
            for qa_id, verdict in (document.get("verdicts") or {}).items():
                if qa_id in bucket:
                    raise ValueError(f"duplicate factuality verdict for {video_id}/{qa_id}")
                if verdict.get("verdict") not in FACTUALITY_VERDICTS:
                    raise ValueError(f"invalid factuality verdict for {video_id}/{qa_id}")
                bucket[str(qa_id)] = dict(verdict)
        elif document.get("schema_version") == "videocap-qa-report/v0.1":
            for video in document.get("videos", []):
                video_id = str(video.get("video_id", ""))
                bucket = output.setdefault(video_id, {})
                for qa_id, verdict in (video.get("factuality") or {}).items():
                    if qa_id in bucket:
                        raise ValueError(f"duplicate factuality verdict for {video_id}/{qa_id}")
                    bucket[str(qa_id)] = dict(verdict)
        else:
            raise ValueError(f"not a factuality file or QA report: {source}")
    return output


def factuality_document(
    record: Mapping[str, Any], verdicts: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Wrap one video's claim verdicts in the versioned JSONL schema."""

    return {
        "schema_version": FACTUALITY_SCHEMA,
        "video_id": record["video_id"],
        "verdicts": {qa_id: dict(verdict) for qa_id, verdict in verdicts.items()},
    }


__all__ = [
    "FACTUALITY_PROMPT",
    "FACTUALITY_SCHEMA",
    "FACTUALITY_VERDICTS",
    "factuality_document",
    "factuality_prompt",
    "load_factuality",
    "parse_factuality_batch",
    "review_factuality",
    "split_claims",
    "summarize_claims",
]
