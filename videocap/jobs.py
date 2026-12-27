"""Browser-facing job orchestration built on the public API.

A UI job is an ordinary annotation run plus two UI-only artifacts inside its run
directory: ``ui_job.json`` (job status) and ``input_manifest.jsonl`` (a copy of the
submitted manifest with absolute video paths, used by the media endpoint). Jobs
started from the CLI remain visible to the UI through :class:`RunBrowser`.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from videocap.config import Config
from videocap.io import atomic_write_json
from videocap.media import check_video_duration

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass
class Job:
    job_id: str
    run_id: str
    manifest_path: Path
    status: str = "queued"  # queued | running | done | failed | interrupted
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def _parse_manifest(data: bytes) -> list[dict[str, Any]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("manifest must be UTF-8 JSONL") from exc
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid manifest JSON at line {line_number}: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"manifest line {line_number} must be a JSON object")
        video_id = record.get("video_id")
        if not isinstance(video_id, str) or not video_id.strip():
            raise ValueError(f"manifest line {line_number} needs a non-empty video_id")
        if video_id in seen:
            raise ValueError(f"duplicate video_id: {video_id}")
        seen.add(video_id)
        duration = record.get("duration_ms")
        if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
            raise ValueError(f"manifest line {line_number} has invalid duration_ms")
        records.append(record)
    if not records:
        raise ValueError("manifest is empty")
    return records


def _resolve_media(records: list[dict[str, Any]], base_dir: Path) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for record in records:
        video_path = Path(record.get("video_path", "")).expanduser()
        if not video_path.is_absolute():
            video_path = (base_dir / video_path).resolve()
        if not video_path.is_file():
            raise ValueError(f"video does not exist: {record.get('video_id')} -> {video_path}")
        check_video_duration(video_path, record["duration_ms"])
        resolved.append({**record, "video_path": str(video_path)})
    return resolved


class JobManager:
    """Starts annotation runs in background threads and reports progress."""

    def __init__(self, runs_root: str | Path = "runs") -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for ui_file in sorted(self.runs_root.glob("*/ui_job.json")):
            data = _load_json(ui_file)
            if not data or not data.get("job_id") or not data.get("run_id"):
                continue
            job = Job(
                job_id=str(data["job_id"]),
                run_id=str(data["run_id"]),
                manifest_path=Path(data.get("manifest_path", "")),
                status=str(data.get("status", "interrupted")),
                error=data.get("error"),
                created_at=str(data.get("created_at", "")),
            )
            if job.status in {"queued", "running"}:
                job.status = "interrupted"
            self._jobs[job.job_id] = job

    def _summary(self, job: Job) -> dict[str, Any]:
        run_dir = self.runs_root / job.run_id
        return {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "status": job.status,
            "error": job.error,
            "created_at": job.created_at,
            "progress": _run_progress(run_dir),
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
            return [self._summary(job) for job in jobs]

    def create(
        self,
        *,
        manifest_bytes: bytes,
        config_document: dict[str, Any],
        split: str | None = None,
        run_id: str | None = None,
        base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Validate inputs, snapshot the manifest and start the run."""

        config = Config.from_dict(config_document)
        records = _resolve_media(_parse_manifest(manifest_bytes), Path(base_dir or ".").resolve())
        resolved_id = run_id or (
            f"ui__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}__{uuid.uuid4().hex[:6]}"
        )
        if not _SAFE_ID.match(resolved_id):
            raise ValueError("run_id may only use letters, digits, '.', '_' and '-'")
        run_dir = self.runs_root / resolved_id
        snapshot = run_dir / "input_manifest.jsonl"
        job = Job(job_id=uuid.uuid4().hex[:12], run_id=resolved_id, manifest_path=snapshot)
        with self._lock:
            if run_dir.exists():
                raise ValueError(f"run already exists: {resolved_id}")
        # The snapshot lives inside ui_staging/ until the worker creates the run directory;
        # run() requires run_dir not to exist yet.
        staging = self.runs_root / "_ui"
        staging.mkdir(parents=True, exist_ok=True)
        snapshot = staging / f"{resolved_id}__{job.job_id}.jsonl"
        snapshot.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        job.manifest_path = snapshot
        with self._lock:
            self._jobs[job.job_id] = job
            thread = threading.Thread(
                target=self._execute,
                args=(job, config, split),
                name=f"videocap-job-{job.job_id}",
                daemon=True,
            )
            self._threads[job.job_id] = thread
            thread.start()
            return self._summary(job)

    def _execute(self, job: Job, config: Config, split: str | None) -> None:
        from videocap import api

        job.status = "running"
        try:
            handle = api.run_pipeline(
                job.manifest_path,
                config,
                output_root=self.runs_root,
                run_id=job.run_id,
                split=split,
                verify_durations=False,
            )
            summary = handle.summary
            job.status = "done"
            if summary.get("failed"):
                job.status = "done_with_failures"
            # Keep the resolved manifest next to the run for the media endpoint.
            snapshots = handle.run_dir / "input_manifest.jsonl"
            if not snapshots.exists() and job.manifest_path.is_file():
                snapshots.write_bytes(job.manifest_path.read_bytes())
        except Exception as exc:  # surfaced in the UI job list
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
        self._persist(job)

    def _persist(self, job: Job) -> None:
        payload = {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "manifest_path": str(job.manifest_path),
            "status": job.status,
            "error": job.error,
            "created_at": job.created_at,
        }
        try:
            atomic_write_json(self.runs_root / job.run_id / "ui_job.json", payload)
        except OSError:
            pass

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return self._summary(job)

    def wait(self, job_id: str, timeout: float | None = 30.0) -> dict[str, Any]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            summary = self.get(job_id)
            if summary["status"] not in {"queued", "running"}:
                return summary
            if deadline is not None and time.monotonic() > deadline:
                return summary
            time.sleep(0.05)


def _run_progress(run_dir: Path) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json") or {}
    manifest = _load_json(run_dir / "manifest.json") or {}
    annotations = _read_jsonl(run_dir / "annotations.jsonl")
    failures = _read_jsonl(run_dir / "failures.jsonl")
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
    }


class RunBrowser:
    """Read-only access to annotation artifacts for the web UI."""

    def __init__(self, runs_root: str | Path = "runs") -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()

    def _dir(self, run_id: str) -> Path:
        if not _SAFE_ID.match(run_id):
            raise ValueError("invalid run id")
        path = self.runs_root / run_id
        if not path.is_dir() or path.name.startswith(("_", ".")):
            raise FileNotFoundError(run_id)
        return path

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.runs_root.is_dir():
            return runs
        for run_dir in sorted(self.runs_root.iterdir(), reverse=True):
            if not run_dir.is_dir() or run_dir.name.startswith(("_", ".")):
                continue
            manifest = _load_json(run_dir / "manifest.json")
            if manifest is None and not (run_dir / "summary.json").is_file():
                continue
            progress = _run_progress(run_dir)
            summary = _load_json(run_dir / "summary.json") or {}
            ui_job = _load_json(run_dir / "ui_job.json") or {}
            runs.append(
                {
                    "run_id": run_dir.name,
                    "created_at": (manifest or {}).get("created_at") or ui_job.get("created_at"),
                    "status": "completed" if summary else "partial",
                    "duration_sec": summary.get("duration_sec"),
                    **progress,
                }
            )
        return runs

    def run_detail(self, run_id: str) -> dict[str, Any]:
        run_dir = self._dir(run_id)
        summary = _load_json(run_dir / "summary.json") or {}
        manifest = _load_json(run_dir / "manifest.json") or {}
        annotations = _read_jsonl(run_dir / "annotations.jsonl")
        failures = _read_jsonl(run_dir / "failures.jsonl")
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

    def qa_ready(self, run_id: str, qa_dir: Path) -> list[str]:
        """Video ids in ``run_id`` whose deterministic QA record is already saved."""

        ready: list[str] = []
        for record in self.run_detail(run_id)["annotations"]:
            video_id = str(record["video_id"])
            if (
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", video_id)
                and (qa_dir / f"{video_id}.json").is_file()
            ):
                ready.append(video_id)
        return ready

    def export(self, run_id: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        run_dir = self._dir(run_id)
        config = _load_json(run_dir / "config.json") or {}
        primary = config.get("pipeline", {}).get("output_name", "annotations.jsonl")
        return (
            primary,
            _read_jsonl(run_dir / primary),
            _read_jsonl(run_dir / "failures.jsonl"),
        )

    def video_file(self, run_id: str, video_id: str) -> Path:
        run_dir = self._dir(run_id)
        for record in _read_jsonl(run_dir / "input_manifest.jsonl"):
            if record.get("video_id") == video_id:
                path = Path(record["video_path"])
                if path.is_file():
                    return path
        raise FileNotFoundError(video_id)

    def media_index(self, run_id: str) -> dict[str, Path]:
        run_dir = self._dir(run_id)
        return {
            str(record["video_id"]): Path(record["video_path"])
            for record in _read_jsonl(run_dir / "input_manifest.jsonl")
            if Path(record.get("video_path", "")).is_file()
        }


__all__ = ["JobManager", "Job", "RunBrowser"]
