"""QA-specific background job helpers split from the generic job registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from videocap.config import Config
from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.run_store import RunStore


def run_qa_job(
    manager: Any,
    job: Any,
    qa_root: Path,
    config_document: dict[str, Any] | None,
    generated_questions: int,
    review_config: dict[str, Any] | None,
    include_choices: bool,
    factuality_config: dict[str, Any] | None = None,
) -> None:
    """Execute one ``qa`` job against the manager's API and persist the result."""

    api = manager._api_module()
    cancel = manager._cancel_events.get(job.job_id)
    if cancel is not None and cancel.is_set():
        job.status = "cancelled"
        job.progress = {"stage": "queued", "phase": "cancelled"}
        manager._persist(job)
        return
    job.status = "running"
    job.progress = {"stage": "running", "phase": "running"}
    manager._persist(job)
    run = manager.runs_root / job.run_id
    try:
        config = Config.from_dict(config_document) if config_document else None
        review_config_obj = Config.from_dict(review_config) if review_config else None
        factuality_config_obj = Config.from_dict(factuality_config) if factuality_config else None
        report_dir = run / "qa_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        review_token = (
            hashlib.sha256(json.dumps(review_config, sort_keys=True).encode()).hexdigest()[:10]
            if review_config
            else "none"
        )
        report_path = report_dir / f"qa-report__{review_token}__g{generated_questions}.json"
        qa_run_dir = Path(qa_root) / f"run__{job.run_id}__{job.job_id[:8]}"
        effective_records, _revs = RunStore(manager.runs_root).effective_annotations(job.run_id)
        qa_input = run / f"qa_input__{job.job_id}.jsonl"
        atomic_write_jsonl(qa_input, effective_records)
        optional = (
            {"factuality_config": factuality_config_obj}
            if factuality_config_obj is not None
            else {}
        )
        result = api.generate_qa(
            qa_input,
            output=run / "qa.jsonl",
            config=config,
            report=report_path if (review_config_obj or factuality_config_obj) else None,
            include_choices=include_choices,
            generated_questions=generated_questions,
            output_root=qa_run_dir,
            run_id="run",
            resume=False,
            review_config=review_config_obj,
            **optional,
            should_stop=cancel.is_set if cancel is not None else None,
        )
        state = {
            "job_id": job.job_id,
            "created_at": job.created_at,
            "report": str(report_path) if (review_config_obj or factuality_config_obj) else None,
            "review_requested": review_config_obj is not None,
            "factuality_requested": factuality_config_obj is not None,
            "qa_run_dir": str(result.run_dir),
        }
        atomic_write_json(run / "qa_latest.json", state)
        if review_config_obj is None:
            atomic_write_json(report_dir / "latest.none.json", state)
        else:
            atomic_write_json(report_dir / "latest.json", state)
        job.progress = {
            "stage": "done",
            "phase": "cancelled" if result.summary.get("interrupted") else "done",
            "succeeded": result.summary["succeeded"],
            "failed": result.summary["failed"],
            "videos": result.summary["videos"],
        }
        if result.summary.get("interrupted") or (cancel is not None and cancel.is_set()):
            job.status = "cancelled"
        elif result.summary.get("failed"):
            job.status = "done_with_failures"
        else:
            job.status = "done"
    except Exception as exc:
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = "failed"
        job.progress = {**job.progress, "phase": "failed"}
    finally:
        manager._cancel_events.pop(job.job_id, None)
    manager._persist(job)


__all__ = ["run_qa_job"]
