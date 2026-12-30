"""File-backed store for annotation runs, revisions, exports and QA report pointers.

This module owns run-directory semantics and has no WSGI or background-job knowledge.
``RunBrowser`` in :mod:`videocap.jobs` remains the backwards-compatible facade.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from videocap.io import atomic_write_jsonl

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class RevisionConflict(ValueError):
    """The revision base changed while an edit was in flight."""


@contextmanager
def run_lock(run_dir: Path, *, timeout: float = 5.0):
    """Cross-process advisory lock on a run (non-blocking retry loop)."""

    lock_path = run_dir.parent / ".locks" / f"{run_dir.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    deadline = __import__("time").monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if __import__("time").monotonic() >= deadline:
                    raise TimeoutError(f"run {run_dir.name} is locked by another process") from None
                __import__("time").sleep(0.05)
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def digest(document: Any) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def run_progress(run_dir: Path) -> dict[str, Any]:
    summary = load_json(run_dir / "summary.json") or {}
    manifest = load_json(run_dir / "manifest.json") or {}
    annotations = read_jsonl(run_dir / "annotations.jsonl")
    failures = read_jsonl(run_dir / "failures.jsonl")
    stage_root = run_dir / "stages"
    running: str | None = None
    if stage_root.is_dir() and not summary:
        done_ids = {record.get("video_id") for record in annotations} | {
            record.get("video_id") for record in failures
        }
        for sample_dir in sorted(stage_root.iterdir()):
            if sample_dir.is_dir() and sample_dir.name not in done_ids:
                running = sample_dir.name
                break
    return {
        "videos": summary.get("videos")
        or manifest.get("dataset", {}).get("videos")
        or len(annotations) + len(failures),
        "succeeded": summary.get("succeeded", len(annotations)),
        "failed": summary.get("failed", len(failures)),
        "current_video": running,
        "failures_by_stage": summary.get("failures", {}).get("by_stage", {}),
        **(load_json(run_dir / "progress.json") or {}),
    }


class RunStore:
    """Read/write run artifacts without managing jobs or HTTP transport."""

    def __init__(self, runs_root: str | Path = "runs") -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()

    def _dir(self, run_id: str) -> Path:
        if not _SAFE_ID.match(run_id):
            raise ValueError("invalid run id")
        path = self.runs_root / run_id
        if not path.is_dir() or path.name.startswith(("_", ".")):
            raise FileNotFoundError(run_id)
        return path

    def list_runs(self, job_status: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        statuses = job_status or {}
        runs: list[dict[str, Any]] = []
        if not self.runs_root.is_dir():
            return runs
        for run_dir in sorted(self.runs_root.iterdir(), reverse=True):
            if not run_dir.is_dir() or run_dir.name.startswith(("_", ".")):
                continue
            manifest = load_json(run_dir / "manifest.json")
            if manifest is None and not (run_dir / "summary.json").is_file():
                continue
            progress = run_progress(run_dir)
            summary = load_json(run_dir / "summary.json") or {}
            ui_job = load_json(run_dir / "ui_job.json") or {}
            stored_status = ui_job.get("status")
            live = statuses.get(run_dir.name)
            if live in {"queued", "running"} and not summary:
                status = live
            elif stored_status == "done_with_failures" and summary:
                status = "done_with_failures"
            elif summary:
                status = "completed"
            else:
                status = "partial"
            runs.append(
                {
                    "run_id": run_dir.name,
                    "created_at": (manifest or {}).get("created_at") or ui_job.get("created_at"),
                    "status": status,
                    "duration_sec": summary.get("duration_sec"),
                    **progress,
                }
            )
        return runs

    def run_detail(self, run_id: str) -> dict[str, Any]:
        run_dir = self._dir(run_id)
        summary = load_json(run_dir / "summary.json") or {}
        manifest = load_json(run_dir / "manifest.json") or {}
        annotations = read_jsonl(run_dir / "annotations.jsonl")
        failures = read_jsonl(run_dir / "failures.jsonl")
        stages: dict[str, str] = {}
        stage_root = run_dir / "stages"
        if stage_root.is_dir():
            for sample_dir in stage_root.iterdir():
                if not sample_dir.is_dir():
                    continue
                if (sample_dir / "failure.json").is_file():
                    stages[sample_dir.name] = "failed"
                elif (sample_dir / "global_caption.json").is_file():
                    stages[sample_dir.name] = "done"
                else:
                    stages[sample_dir.name] = "running"
        return {
            "run_id": run_id,
            "summary": summary,
            "dataset": manifest.get("dataset", {}),
            "annotations": annotations,
            "failures": failures,
            "stages": stages,
        }

    def revisions_path(self, run_id: str) -> Path:
        return self._dir(run_id) / "revisions.jsonl"

    def load_revisions(self, run_id: str) -> dict[str, dict[str, Any]]:
        revisions: dict[str, dict[str, Any]] = {}
        for revision in read_jsonl(self.revisions_path(run_id)):
            video_id = revision.get("video_id")
            if isinstance(video_id, str) and video_id:
                revisions[video_id] = revision
        return revisions

    def save_revision(
        self,
        run_id: str,
        record: Mapping[str, Any],
        *,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        run_dir = self._dir(run_id)
        with run_lock(run_dir):
            return self.save_revision_locked(run_dir, run_id, record, expected_revision)

    def save_revision_locked(
        self, run_dir: Path, run_id: str, record: Mapping[str, Any], expected_revision: int | None
    ) -> dict[str, Any]:
        from datetime import datetime, timezone

        from videocap.schema import validate_record

        original = next(
            (
                item
                for item in read_jsonl(run_dir / "annotations.jsonl")
                if item.get("video_id") == record.get("video_id")
            ),
            None,
        )
        if original is None:
            raise ValueError(f"video {record.get('video_id')!r} has no annotation in run {run_id}")
        video_id = str(record["video_id"])
        current = self.load_revisions(run_id).get(video_id)
        current_number = int(current["revision"]) if current else 0
        if expected_revision is not None and expected_revision != current_number:
            raise RevisionConflict(
                f"video {video_id!r} is at revision {current_number}, expected {expected_revision}"
            )
        revision_number = current_number + 1
        payload: dict[str, Any] = {
            "schema_version": "videocap-revision/v0.1",
            "run_id": run_id,
            "video_id": video_id,
            "revision": revision_number,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_sha256": digest(original),
            "captions": dict(record.get("captions", {})),
            "events": list(record.get("events", [])),
            "record": {key: value for key, value in record.items() if not key.startswith("_")},
        }
        payload["record"] = {
            k: v for k, v in payload["record"].items() if k not in {"source_sha256", "revision"}
        }
        validate_record(payload["record"])
        atomic_write_jsonl(
            run_dir / "edit_attempts.jsonl",
            [
                *[
                    item
                    for item in read_jsonl(run_dir / "edit_attempts.jsonl")
                    if item.get("video_id") == video_id
                ],
                {"video_id": video_id, "number": revision_number},
            ],
        )
        atomic_write_jsonl(
            run_dir / "revisions.jsonl",
            [*read_jsonl(run_dir / "revisions.jsonl"), payload],
        )
        return {key: payload[key] for key in ("video_id", "revision")}

    def effective_annotations(
        self, run_id: str
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        base = self.run_detail(run_id)["annotations"]
        revisions = self.load_revisions(run_id)
        result: list[dict[str, Any]] = []
        for record in base:
            revision = revisions.get(str(record["video_id"]))
            result.append(revision["record"] if revision is not None else record)
        return result, revisions

    def export(self, run_id: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        run_dir = self._dir(run_id)
        config = load_json(run_dir / "config.json") or {}
        primary = config.get("pipeline", {}).get("output_name", "annotations.jsonl")
        effective, _revisions = self.effective_annotations(run_id)
        return primary, effective, read_jsonl(run_dir / "failures.jsonl")

    def video_file(self, run_id: str, video_id: str) -> Path:
        run_dir = self._dir(run_id)
        for record in read_jsonl(run_dir / "input_manifest.jsonl"):
            if record.get("video_id") == video_id:
                path = Path(record["video_path"])
                if path.is_file():
                    return path
        raise FileNotFoundError(video_id)

    def media_index(self, run_id: str) -> dict[str, Path]:
        run_dir = self._dir(run_id)
        return {
            str(record["video_id"]): Path(record["video_path"])
            for record in read_jsonl(run_dir / "input_manifest.jsonl")
            if Path(record.get("video_path", "")).is_file()
        }

    def qa_ready(self, run_id: str, qa_dir: Path) -> list[str]:
        ready: list[str] = []
        effective, _revisions = self.effective_annotations(run_id)
        for record in effective:
            video_id = str(record["video_id"])
            if not _SAFE_ID.match(video_id):
                continue
            data = load_json(qa_dir / run_id / f"{video_id}.json")
            if data is not None and data.get("source_sha256") == digest(record):
                ready.append(video_id)
        return ready

    def latest_qa_report(self, run_id: str) -> tuple[str | None, Path | None]:
        run_dir = self._dir(run_id)
        reports = run_dir / "qa_reports"
        reviewed = load_json(reports / "latest.json") if reports.is_dir() else None
        plain = load_json(reports / "latest.none.json") if reports.is_dir() else None
        reviewed_at = str(reviewed.get("created_at", "")) if reviewed else ""
        plain_at = str(plain.get("created_at", "")) if plain else ""
        if reviewed is not None and reviewed_at >= plain_at:
            path = Path(str(reviewed.get("report", "")))
            if path.is_file():
                return "reviewed", path
            return "reviewed_missing", None
        if plain is not None:
            value = plain.get("report")
            if isinstance(value, str) and value and Path(value).is_file():
                return "unreviewed", Path(value)
            return "unreviewed", None
        return None, None


__all__ = [
    "RevisionConflict",
    "RunStore",
    "digest",
    "load_json",
    "read_jsonl",
    "run_lock",
    "run_progress",
]
