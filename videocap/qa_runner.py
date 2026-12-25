"""Resumable batch QA generation over a JSONL annotation file."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.qa import build_qa_record, generate_qa, qa_quality_report, validate_qa_provenance
from videocap.qa_review import review_examples
from videocap.schema import validate_qa_record

_RUN_SCHEMA = "videocap-qa-run/v0.1"
_REPORT_SCHEMA = "videocap-qa-report/v0.1"


@dataclass(frozen=True)
class QARunResult:
    run_dir: Path
    annotations: Path
    report: Path | None
    summary: Mapping[str, Any]


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid QA record at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"QA record at {path}:{line_number} must be an object")
            records.append(record)
    return records


def _build_document(
    record: Mapping[str, Any],
    *,
    split: str,
    include_choices: bool,
    llm: LLM | None,
    generated_questions: int,
) -> dict[str, Any]:
    document = build_qa_record(record, split=split, include_choices=include_choices)
    if llm is not None:
        generated = generate_qa(record, llm, split=split, count=generated_questions)
        document["examples"].extend(generated["examples"])
        if generated.get("rejected"):
            document["rejected"] = generated["rejected"]
    validate_qa_provenance(document, record)
    validate_qa_record(document)
    return document


def run_qa(
    records: Sequence[Mapping[str, Any]],
    *,
    output: str | Path,
    report: str | Path | None = None,
    split: str = "unspecified",
    include_choices: bool = True,
    generate_llm: LLM | None = None,
    generated_questions: int = 4,
    output_root: str | Path = "qa_runs",
    run_id: str | None = None,
    resume: bool = False,
    max_batch_failures: int | None = None,
    review_llm: LLM | None = None,
) -> QARunResult:
    """Build QA for every annotation, saving progress after each video.

    A run directory under ``output_root/<run_id>`` holds the checksummed input copy,
    the per-video QA records in the requested order, failures, and a summary. With
    ``resume=True`` the run checks the input, split, options and LLM model settings
    against the original run, skips videos already saved, and retries the rest.
    ``max_batch_failures`` stops after that many consecutive failed videos while keeping
    everything finished so far; resuming with the same run ID continues from there.

    When ``review_llm`` is given, every QA example of a newly generated video is also
    reviewed by an LLM against the captions of its cited events. The finished reviews
    for a video are saved as ``review/<video_id>.json`` inside the run directory; a
    video whose review failed keeps its checkpointed QA but is retried on resume, so
    the review is not re-done for videos that already have one. Review verdicts are
    reported under ``reviews`` in the quality report only; they never change or
    remove generated examples.
    """

    if generated_questions < 1:
        raise ValueError("generated questions must be positive")
    if max_batch_failures is not None and max_batch_failures < 1:
        raise ValueError("max_batch_failures must be positive when set")
    output_path = Path(output).expanduser().resolve()
    report_path = Path(report).expanduser().resolve() if report else None
    if report_path == output_path:
        raise ValueError("QA output and report must be different paths")
    if resume and run_id is None:
        raise ValueError("resume requires an explicit run_id")
    resolved_id = (
        run_id
        or f"qa__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}__{uuid.uuid4().hex[:8]}"
    )
    if Path(resolved_id).name != resolved_id:
        raise ValueError("run_id must be a plain directory name")
    run_dir = Path(output_root).expanduser().resolve() / resolved_id
    llm_settings: dict[str, Any] | None = None
    if generate_llm is not None:
        client = getattr(generate_llm.chat, "client", None)
        llm_settings = {
            "model": generate_llm.chat.model,
            "base_url": str(client.base_url) if client is not None else None,
            "extra_body": hashlib.sha256(
                json.dumps(generate_llm.chat.extra_body, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "max_tokens": generate_llm.chat.max_tokens,
        }
    settings = {
        "split": split,
        "include_choices": include_choices,
        "generated_questions": generated_questions if generate_llm is not None else 0,
        "llm": llm_settings,
        "review": None
        if review_llm is None
        else {"model": review_llm.chat.model, "max_tokens": review_llm.chat.max_tokens},
    }
    ids: list[str] = []
    for record in records:
        video_id = record.get("video_id")
        if not isinstance(video_id, str) or not video_id:
            raise ValueError("every annotation record needs a non-empty string video_id")
        if video_id in ids:
            raise ValueError(f"duplicate video_id in QA input: {video_id}")
        ids.append(video_id)
    input_sha = hashlib.sha256(
        json.dumps(list(records), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    settings_sha = hashlib.sha256(
        json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    documents_by_id: dict[str, Mapping[str, Any]] = {}
    reviews_by_id: dict[str, Mapping[str, Any]] = {}
    if resume:
        run_file = run_dir / "run.json"
        if not run_file.is_file():
            raise ValueError(f"cannot resume QA run: missing {run_file}")
        previous = json.loads(run_file.read_text(encoding="utf-8"))
        if not isinstance(previous, Mapping):
            raise ValueError("cannot resume QA run: run.json is not valid")
        if previous.get("input_sha256") != input_sha:
            raise ValueError("cannot resume QA run: input annotations have changed")
        if previous.get("settings_sha256") != settings_sha:
            raise ValueError("cannot resume QA run: split/options/LLM settings have changed")
        run_dir.mkdir(parents=True, exist_ok=True)
        expected_ids = [str(record["video_id"]) for record in records]
        for document in _load_jsonl(run_dir / "qa.jsonl"):
            video_id = document.get("video_id")
            if video_id not in expected_ids:
                raise ValueError(f"cannot resume QA run: unknown video {video_id!r}")
            if video_id in documents_by_id:
                raise ValueError(f"cannot resume QA run: duplicate video {video_id!r}")
            try:
                validate_qa_record(document)
            except Exception as exc:
                raise ValueError(
                    f"cannot resume QA run: saved QA for {video_id!r} is invalid: {exc}"
                ) from exc
            documents_by_id[str(video_id)] = document
        if review_llm is not None:
            review_dir = run_dir / "review"
            for document in documents_by_id.values():
                saved_review = review_dir / f"{document['video_id']}.json"
                if saved_review.is_file():
                    reviews_by_id[str(document["video_id"])] = json.loads(
                        saved_review.read_text(encoding="utf-8")
                    )
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(
            run_dir / "run.json",
            {
                "schema_version": _RUN_SCHEMA,
                "run_id": resolved_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_sha256": input_sha,
                "settings_sha256": settings_sha,
                "videos": len(records),
                **settings,
            },
        )

    def ordered(current: Mapping[str, Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [
            current[str(record["video_id"])]
            for record in records
            if str(record["video_id"]) in current
        ]

    started = time.perf_counter()
    failures: dict[str, Mapping[str, Any]] = {}

    def failure_rows() -> list[Mapping[str, Any]]:
        return [
            failures[str(record["video_id"])]
            for record in records
            if str(record["video_id"]) in failures
        ]

    def write_report() -> None:
        if report_path is None:
            return
        quality = {
            "schema_version": _REPORT_SCHEMA,
            "videos": [
                {
                    "video_id": document["video_id"],
                    "split": document["split"],
                    **qa_quality_report(document, record),
                    **(
                        {"reviews": reviews_by_id[str(document["video_id"])]}
                        if review_llm is not None and str(document["video_id"]) in reviews_by_id
                        else {}
                    ),
                }
                for record in records
                if (document := documents_by_id.get(str(record["video_id"]))) is not None
            ],
        }
        atomic_write_json(report_path, quality)

    def write_run_files() -> None:
        atomic_write_jsonl(run_dir / "qa.jsonl", ordered(documents_by_id))
        atomic_write_jsonl(run_dir / "failures.jsonl", failure_rows())
        write_report()

    write_run_files()
    consecutive_failures = 0
    stopped_early = False
    for record in records:
        video_id = str(record["video_id"])
        if video_id in documents_by_id:
            continue
        try:
            document = _build_document(
                record,
                split=split,
                include_choices=include_choices,
                llm=generate_llm,
                generated_questions=generated_questions,
            )
            if review_llm is not None and video_id not in reviews_by_id:
                results = review_examples(document["examples"], record, review_llm)
                atomic_write_json(run_dir / "review" / f"{video_id}.json", results)
                reviews_by_id[video_id] = results
            documents_by_id[video_id] = document
            failures.pop(video_id, None)
            consecutive_failures = 0
        except Exception as exc:
            failures[video_id] = {
                "video_id": video_id,
                "error_type": type(exc).__name__,
                "message": str(exc) or type(exc).__name__,
            }
            consecutive_failures += 1
        write_run_files()
        if max_batch_failures is not None and consecutive_failures >= max_batch_failures:
            stopped_early = True
            break

    atomic_write_jsonl(output_path, ordered(documents_by_id))
    atomic_write_jsonl(run_dir / "failures.jsonl", failure_rows())
    write_report()
    summary = {
        "run_id": resolved_id,
        "videos": len(records),
        "succeeded": len(documents_by_id),
        "failed": len(failures),
        "stopped_early": stopped_early,
        "duration_sec": round(time.perf_counter() - started, 3),
    }
    atomic_write_json(run_dir / "summary.json", summary)
    return QARunResult(run_dir, output_path, report_path, summary)


__all__ = ["QARunResult", "run_qa"]
