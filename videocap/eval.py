"""Deterministic reference-based evaluation for VideoCap annotations."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from videocap.schema import validate_record
from videocap.structured import DIMENSIONS

DEFAULT_THRESHOLDS = {
    "global_caption_f1": 0.5,
    "event_boundary_iou": 0.5,
    "event_caption_f1": 0.5,
    "temporal_coverage_delta": 0.2,
    "consistency": 0.5,
    "hallucination": 0.5,
}

_CJK_RANGES = (
    "\u3040-\u30ff"  # Hiragana and Katakana
    "\u3400-\u4dbf"  # CJK Unified Ideographs Extension A
    "\u4e00-\u9fff"  # CJK Unified Ideographs
    "\uf900-\ufaff"  # CJK Compatibility Ideographs
    "\uac00-\ud7af"  # Hangul syllables
)
_TOKEN_PATTERN = re.compile(rf"[{_CJK_RANGES}]|[^\W{_CJK_RANGES}]+", re.UNICODE)
_CJK_RUN_PATTERN = re.compile(rf"[{_CJK_RANGES}]+|[^\W{_CJK_RANGES}]+", re.UNICODE)
TOKENIZER_MODES = ("cjk_char", "cjk_bigram")
DEFAULT_TOKENIZER = "cjk_char"
_TOKENIZER_MODES = TOKENIZER_MODES
_TIE_TOLERANCE = 1e-9
_LOWER_IS_BETTER = frozenset({"temporal_coverage_delta", "hallucination", "contradiction_rate"})


def _validate_tokenizer(tokenizer: str) -> str:
    if tokenizer not in _TOKENIZER_MODES:
        raise ValueError(
            f"unknown tokenizer {tokenizer!r}; choose one of {', '.join(_TOKENIZER_MODES)}"
        )
    return tokenizer


def _tokens(text: str, tokenizer: str = DEFAULT_TOKENIZER) -> Counter[str]:
    """Tokenize text for lexical metrics.

    Latin words stay whole words. CJK text has no word spaces:
    ``cjk_char`` (the default, historical behaviour) counts each CJK character;
    ``cjk_bigram`` counts overlapping character bigrams inside CJK runs, which also
    measures local word order (single CJK characters in a run contribute one unigram).
    """

    _validate_tokenizer(tokenizer)
    if tokenizer == "cjk_char":
        return Counter(token.casefold() for token in _TOKEN_PATTERN.findall(text))
    tokens: list[str] = []
    for run in _CJK_RUN_PATTERN.findall(text):
        if not re.fullmatch(rf"[{_CJK_RANGES}]+", run):
            tokens.append(run.casefold())
            continue
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return Counter(tokens)


def _overlap(candidate: Counter[str], reference: Counter[str]) -> int:
    return sum((candidate & reference).values())


def _precision(candidate: Counter[str], reference: Counter[str]) -> float:
    count = sum(candidate.values())
    return _overlap(candidate, reference) / count if count else 1.0


def _f1(candidate: str, reference: str, tokenizer: str = DEFAULT_TOKENIZER) -> float:
    candidate_tokens = _tokens(candidate, tokenizer)
    reference_tokens = _tokens(reference, tokenizer)
    overlap = _overlap(candidate_tokens, reference_tokens)
    candidate_count = sum(candidate_tokens.values())
    reference_count = sum(reference_tokens.values())
    total = candidate_count + reference_count
    return 2 * overlap / total if total else 1.0


def _interval_iou(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    intersection = max(
        0,
        min(left["end_ms"], right["end_ms"]) - max(left["start_ms"], right["start_ms"]),
    )
    union = max(left["end_ms"], right["end_ms"]) - min(left["start_ms"], right["start_ms"])
    return intersection / union if union else 0.0


def _match_events(
    candidates: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
) -> tuple[tuple[int, int, float], ...]:
    pairs = sorted(
        (
            (_interval_iou(candidate, reference), candidate_index, reference_index)
            for candidate_index, candidate in enumerate(candidates)
            for reference_index, reference in enumerate(references)
        ),
        reverse=True,
    )
    used_candidates: set[int] = set()
    used_references: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, candidate_index, reference_index in pairs:
        if iou <= 0:
            break
        if candidate_index in used_candidates or reference_index in used_references:
            continue
        used_candidates.add(candidate_index)
        used_references.add(reference_index)
        matches.append((candidate_index, reference_index, iou))
    return tuple(matches)


def _coverage(events: Sequence[Mapping[str, Any]], duration_ms: int) -> float:
    intervals = sorted((event["start_ms"], event["end_ms"]) for event in events)
    covered = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            covered += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return (covered + end - start) / duration_ms


def evaluate_record(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    tokenizer: str = DEFAULT_TOKENIZER,
    factuality: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one annotation against a reference and apply acceptance thresholds.

    ``factuality`` optionally supplies evidence-relative QA verdicts (the ``factuality``
    map from a QA quality report or ``{"qa_id": {"verdict": ...}}``). Only when it is
    present are ``factuality_f1`` (supported / all verdicts) and ``contradiction_rate``
    (contradicted / all verdicts) added to the metric dictionary; callers can enforce
    them via ``thresholds`` (e.g. ``{"factuality_f1": 0.8, "contradiction_rate": 0.1}``).
    Without it the legacy metrics and the default acceptance decision are unchanged.
    """

    _validate_tokenizer(tokenizer)
    validate_record(candidate)
    validate_record(reference)
    if candidate["video_id"] != reference["video_id"]:
        raise ValueError("candidate and reference video_id must match")
    if candidate["duration_ms"] != reference["duration_ms"]:
        raise ValueError("candidate and reference duration_ms must match")

    caption_scores = {
        dimension: _f1(
            candidate["captions"][dimension],
            reference["captions"][dimension],
            tokenizer=tokenizer,
        )
        for dimension in DIMENSIONS
    }
    matches = _match_events(candidate["events"], reference["events"])
    boundary_iou = sum(match[2] for match in matches) / max(
        len(candidate["events"]), len(reference["events"])
    )
    event_caption_f1 = sum(
        _f1(
            candidate["events"][candidate_index]["caption"],
            reference["events"][reference_index]["caption"],
            tokenizer=tokenizer,
        )
        for candidate_index, reference_index, _ in matches
    ) / max(len(candidate["events"]), len(reference["events"]))

    candidate_event_text = " ".join(event["caption"] for event in candidate["events"])
    candidate_all_text = " ".join((*candidate["captions"].values(), candidate_event_text))
    reference_all_text = " ".join(
        (*reference["captions"].values(), *(event["caption"] for event in reference["events"]))
    )
    candidate_coverage = _coverage(candidate["events"], candidate["duration_ms"])
    reference_coverage = _coverage(reference["events"], reference["duration_ms"])
    metrics = {
        "global_caption_f1": sum(caption_scores.values()) / len(caption_scores),
        "event_boundary_iou": boundary_iou,
        "event_caption_f1": event_caption_f1,
        "temporal_coverage": candidate_coverage,
        "temporal_coverage_delta": abs(candidate_coverage - reference_coverage),
        "consistency": _precision(
            _tokens(candidate["captions"]["detailed"], tokenizer),
            _tokens(candidate_event_text, tokenizer),
        ),
        "hallucination": 1.0
        - _precision(
            _tokens(candidate_all_text, tokenizer),
            _tokens(reference_all_text, tokenizer),
        ),
    }
    if factuality is not None:
        if not isinstance(factuality, Mapping):
            raise ValueError("factuality must map qa_id to a verdict object")
        verdicts = [
            entry.get("verdict") for entry in factuality.values() if isinstance(entry, Mapping)
        ]
        if any(
            verdict not in {"supported", "contradicted", "unverifiable"} for verdict in verdicts
        ):
            raise ValueError("factuality verdict must be supported, contradicted or unverifiable")
        total = len(verdicts)
        metrics["factuality_f1"] = (
            sum(verdict == "supported" for verdict in verdicts) / total if total else 1.0
        )
        metrics["contradiction_rate"] = (
            sum(verdict == "contradicted" for verdict in verdicts) / total if total else 0.0
        )
    accepted = all(
        metrics[name] <= threshold if name in _LOWER_IS_BETTER else metrics[name] >= threshold
        for name, threshold in thresholds.items()
    )
    result = {
        "video_id": candidate["video_id"],
        "accepted": accepted,
        "caption_f1_by_dimension": caption_scores,
        "matched_events": len(matches),
        "candidate_events": len(candidate["events"]),
        "reference_events": len(reference["events"]),
        "metrics": metrics,
    }
    if factuality is not None:
        verdicts = [
            entry.get("verdict") for entry in factuality.values() if isinstance(entry, Mapping)
        ]
        result["factuality_summary"] = {
            "answers": len(verdicts),
            "supported": sum(verdict == "supported" for verdict in verdicts),
            "contradicted": sum(verdict == "contradicted" for verdict in verdicts),
            "unverifiable": sum(verdict == "unverifiable" for verdict in verdicts),
        }
    return result


def _dataset_split(
    split: str,
    *groups: Sequence[Mapping[str, Any]],
) -> str:
    """Resolve the report split when the caller did not specify one.

    Uses the unique ``split`` value carried by the records; mixed labels or no labels
    fall back to ``unspecified`` so reports from untagged data keep the old behaviour.
    """

    if split != "unspecified":
        return split
    labels = {
        record["split"].strip()
        for group in groups
        for record in group
        if isinstance(record.get("split"), str) and record["split"].strip()
    }
    if len(labels) == 1:
        return next(iter(labels))
    return split


def evaluate_dataset(
    candidates: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    split: str = "unspecified",
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    tokenizer: str = DEFAULT_TOKENIZER,
    factuality: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate an aligned dataset and return per-video and macro metrics.

    ``factuality`` optionally maps ``video_id`` to that video's QA factuality verdicts
    (as stored in a QA quality report's ``videos[].factuality``). Only supplied videos get
    factuality metrics; videos without verdicts do not dilute dataset means.
    """

    _validate_tokenizer(tokenizer)
    split = _dataset_split(split, candidates, references)
    candidate_by_id = {record["video_id"]: record for record in candidates}
    reference_by_id = {record["video_id"]: record for record in references}
    if len(candidate_by_id) != len(candidates) or len(reference_by_id) != len(references):
        raise ValueError("video_id values must be unique")
    if candidate_by_id.keys() != reference_by_id.keys():
        raise ValueError("candidate and reference video_id sets must match")
    records = [
        evaluate_record(
            candidate_by_id[video_id],
            reference_by_id[video_id],
            thresholds=thresholds,
            tokenizer=tokenizer,
            factuality=(factuality or {}).get(video_id),
        )
        for video_id in sorted(candidate_by_id)
    ]
    metric_names = tuple(
        name
        for name in records[0]["metrics"]
        if all(name in record["metrics"] for record in records)
    )
    aggregate = {
        name: sum(record["metrics"][name] for record in records) / len(records)
        for name in metric_names
    }
    aggregate.update(
        {
            f"caption_f1_by_dimension.{dimension}": sum(
                record["caption_f1_by_dimension"][dimension] for record in records
            )
            / len(records)
            for dimension in DIMENSIONS
        }
    )
    report = {
        "schema_version": "videocap-eval/v0.1",
        "split": split,
        "thresholds": dict(thresholds),
        "tokenizer": tokenizer,
        "videos": len(records),
        "accepted": sum(record["accepted"] for record in records),
        "aggregate": aggregate,
        "records": records,
    }
    if factuality is not None:
        supplied = [
            records[i]["factuality_summary"]
            for i in range(len(records))
            if "factuality_summary" in records[i]
        ]
        report["factuality_summary"] = {
            "videos_with_verdicts": len(supplied),
            "videos_without_verdicts": len(records) - len(supplied),
            "answers": sum(item["answers"] for item in supplied),
            "supported": sum(item["supported"] for item in supplied),
            "contradicted": sum(item["contradicted"] for item in supplied),
            "unverifiable": sum(item["unverifiable"] for item in supplied),
        }
    return report


@dataclass(frozen=True)
class ReferenceSet:
    """A named, reference-annotations document for one candidate run."""

    name: str
    records: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("reference name must be non-empty")
        if Path(self.name).name != self.name or self.name in {".", ".."}:
            raise ValueError("reference name must be a plain name")
        if not self.records:
            raise ValueError(f"reference {self.name!r} contains no records")


def _comparison_direction(metric: str) -> str:
    return "lower_is_better" if metric in _LOWER_IS_BETTER else "higher_is_better"


def evaluate_references(
    candidates: Sequence[Mapping[str, Any]],
    references: Sequence[ReferenceSet],
    *,
    split: str = "unspecified",
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    tokenizer: str = DEFAULT_TOKENIZER,
    factuality: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate set against several named references and compare them.

    Every reference must contain the same video_id set as the candidates. The report
    keeps per-reference aggregate metrics, a per-video comparison matrix, and the best
    reference per metric (``winner`` is ``None`` on ties).
    """

    if not references:
        raise ValueError("at least one reference set is required")
    names = [reference.name for reference in references]
    if len(set(names)) != len(names):
        raise ValueError("reference names must be unique")
    candidate_ids = [record["video_id"] for record in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("video_id values must be unique")
    for reference in references:
        reference_ids = {record["video_id"] for record in reference.records}
        if reference_ids != set(candidate_ids):
            raise ValueError(f"reference {reference.name!r} video_id set must match the candidates")

    split = _dataset_split(split, candidates, *(reference.records for reference in references))
    expected_ids = sorted(candidate_ids)
    entries: list[dict[str, Any]] = []
    metric_names: tuple[str, ...] | None = None
    for reference in references:
        report = evaluate_dataset(
            candidates,
            reference.records,
            split=split,
            thresholds=thresholds,
            tokenizer=tokenizer,
            factuality=factuality,
        )
        report_ids = tuple(row["video_id"] for row in report["records"])
        if report_ids != tuple(expected_ids):
            raise AssertionError("evaluated record order is inconsistent")
        if metric_names is None:
            metric_names = tuple(report["aggregate"])
        elif tuple(report["aggregate"]) != metric_names:
            raise AssertionError("evaluation metrics differ between references")
        accepted_rate = report["accepted"] / report["videos"]
        aggregates = {**report["aggregate"], "accepted_rate": accepted_rate}
        for dimension in DIMENSIONS:
            aggregates[f"caption_f1_by_dimension.{dimension}"] = (
                sum(record["caption_f1_by_dimension"][dimension] for record in report["records"])
                / report["videos"]
            )
        entries.append(
            {
                "name": reference.name,
                "videos": report["videos"],
                "accepted": report["accepted"],
                "aggregate": aggregates,
                "records": report["records"],
            }
        )

    comparison: dict[str, dict[str, Any]] = {}
    assert metric_names is not None
    dimension_metrics = tuple(f"caption_f1_by_dimension.{dimension}" for dimension in DIMENSIONS)
    for metric in (*metric_names, *dimension_metrics, "accepted_rate"):
        values = {entry["name"]: entry["aggregate"][metric] for entry in entries}
        direction = _comparison_direction(metric)
        best_value = (
            min(values.values()) if direction == "lower_is_better" else max(values.values())
        )
        best_references = [
            name
            for name, value in values.items()
            if math.isclose(value, best_value, rel_tol=0.0, abs_tol=_TIE_TOLERANCE)
        ]
        comparison[metric] = {
            "direction": direction,
            "values": values,
            "best_value": best_value,
            "best_references": best_references,
            "winner": best_references[0] if len(best_references) == 1 else None,
        }

    per_video = [
        {
            "video_id": video_id,
            "references": {
                entry["name"]: {
                    "accepted": entry["records"][index]["accepted"],
                    "metrics": entry["records"][index]["metrics"],
                    "caption_f1_by_dimension": entry["records"][index]["caption_f1_by_dimension"],
                }
                for entry in entries
            },
        }
        for index, video_id in enumerate(expected_ids)
    ]

    return {
        "schema_version": "videocap-eval/v0.2",
        "split": split,
        "thresholds": dict(thresholds),
        "tokenizer": tokenizer,
        "videos": len(candidate_ids),
        "references": entries,
        "comparison": comparison,
        "per_video": per_video,
    }


__all__ = [
    "DEFAULT_THRESHOLDS",
    "DEFAULT_TOKENIZER",
    "TOKENIZER_MODES",
    "ReferenceSet",
    "evaluate_dataset",
    "evaluate_record",
    "evaluate_references",
]
