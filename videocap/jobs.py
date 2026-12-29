"""Browser-facing job orchestration built on the public API.

A UI job is an ordinary annotation run plus two UI-only artifacts inside its run
directory: ``ui_job.json`` (job status) and ``input_manifest.jsonl`` (a copy of the
submitted manifest with absolute video paths, used by the media endpoint). Jobs
started from the CLI remain visible to the UI through :class:`RunBrowser`.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import re
import threading
import time
import time as _time
import uuid
from collections.abc import Callable, Mapping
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
    operation: str = "annotate"  # annotate | qa
    progress: dict[str, Any] = field(default_factory=dict)


def _digest(document: Any) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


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


@contextlib.contextmanager
def _run_lock(run_dir: Path, *, timeout: float = 5.0):
    """Cross-process advisory lock on a run directory (non-blocking retry loop)."""

    if fcntl is None:
        yield
        return
    lock_path = run_dir.parent / ".locks" / f"{run_dir.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    deadline = _time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if _time.monotonic() >= deadline:
                    raise TimeoutError(f"run {run_dir.name} is locked by another process") from None
                _time.sleep(0.05)
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class RevisionConflict(ValueError):
    """The revision base changed while an edit was in flight."""


class JobManager:
    """Starts annotation runs in background threads and reports progress."""

    def __init__(
        self,
        runs_root: str | Path = "runs",
        on_change: Callable[[], None] | None = None,
        api: Any = None,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._on_change = on_change
        self._api = api
        self._cancel_events: dict[str, threading.Event] = {}
        self.max_finished_jobs = 200
        self._load_existing()

    def _existing_run_ids(self) -> set[str]:
        return {
            job.run_id
            for job in self._jobs.values()
            if job.operation == "annotate"
            and (self.runs_root / job.run_id / "manifest.json").is_file()
        }

    @staticmethod
    def _effective_annotations(
        run_dir: Path,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Annotations with saved human revisions applied (same semantics as RunBrowser)."""

        annotations = _read_jsonl(run_dir / "annotations.jsonl")
        revisions: dict[str, dict[str, Any]] = {}
        for revision in _read_jsonl(run_dir / "revisions.jsonl"):
            video_id = revision.get("video_id")
            if isinstance(video_id, str) and video_id:
                revisions[video_id] = revision
        effective = []
        for record in annotations:
            revision = revisions.get(str(record.get("video_id")))
            effective.append(revision["record"] if revision is not None else record)
        return effective, revisions

    def _api_module(self) -> Any:
        if self._api is not None:
            return self._api
        from videocap import api

        return api

    def _load_existing(self) -> None:
        for ui_file in sorted(self.runs_root.glob("*/ui*.json")):
            if ui_file.name not in {"ui_job.json", "ui_qa_job.json"}:
                continue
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
                operation=str(data.get("operation", "annotate")),
            )
            if job.status in {"queued", "running"}:
                job.status = "interrupted"
            self._jobs[job.job_id] = job

    def _prune_finished(self) -> None:
        """Keep memory bounded: drop the oldest finished job objects beyond the cap."""

        finished = [job for job in self._jobs.values() if job.status not in {"queued", "running"}]
        excess = len(finished) - self.max_finished_jobs
        if excess <= 0:
            return
        finished.sort(key=lambda job: job.created_at)
        for job in finished[:excess]:
            self._jobs.pop(job.job_id, None)
            self._threads.pop(job.job_id, None)

    def _active_run_ids(self) -> set[str]:
        """Runs with a queued or running background thread in this process."""

        return {job.run_id for job in self._jobs.values() if job.status in {"queued", "running"}}

    def _summary(self, job: Job) -> dict[str, Any]:
        run_dir = self.runs_root / job.run_id
        return {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "operation": job.operation,
            "status": job.status,
            "error": job.error,
            "created_at": job.created_at,
            "progress": {**_run_progress(run_dir), **job.progress},
        }

    def latest_qa_report(self, run_id: str) -> tuple[str | None, Path | None]:
        """Return (report selection, path): latest.json (reviewed), latest.none.json or None."""

        run_dir = self.runs_root / run_id
        reports = run_dir / "qa_reports"
        reviewed = _load_json(reports / "latest.json") if reports.is_dir() else None
        plain = _load_json(reports / "latest.none.json") if reports.is_dir() else None
        reviewed_at = str(reviewed.get("created_at", "")) if reviewed else ""
        plain_at = str(plain.get("created_at", "")) if plain else ""
        if reviewed is not None and reviewed_at >= plain_at:
            path = Path(str(reviewed.get("report", "")))
            if path.is_file():
                return "reviewed", path
            return "reviewed_missing", None
        if plain is not None:
            return "unreviewed", None
        return None, None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)
            return [self._summary(job) for job in jobs]

    def job_for_run(self, run_id: str) -> dict[str, Any] | None:
        """Latest job in this process for ``run_id`` (used to inject live status)."""

        with self._lock:
            matching = [
                job
                for job in self._jobs.values()
                if job.run_id == run_id and job.operation == "annotate"
            ]
            if not matching:
                return None
            latest = max(matching, key=lambda job: job.created_at)
            return self._summary(latest)

    def create(
        self,
        *,
        manifest_bytes: bytes,
        config_document: dict[str, Any],
        split: str | None = None,
        run_id: str | None = None,
        base_dir: str | Path | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        """Validate inputs, snapshot the manifest and start the run.

        With ``resume=True`` the run directory already exists and the job is queued as a
        retry of its failed videos; a run that is already queued or running is refused.
        """

        config = Config.from_dict(config_document)
        if resume:
            records = _parse_manifest(manifest_bytes)
        else:
            records = _resolve_media(
                _parse_manifest(manifest_bytes), Path(base_dir or ".").resolve()
            )
        resolved_id = run_id or (
            f"ui__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}__{uuid.uuid4().hex[:6]}"
        )
        if not _SAFE_ID.match(resolved_id):
            raise ValueError("run_id may only use letters, digits, '.', '_' and '-'")
        run_dir = self.runs_root / resolved_id
        snapshot = run_dir / "input_manifest.jsonl"
        job = Job(job_id=uuid.uuid4().hex[:12], run_id=resolved_id, manifest_path=snapshot)
        with self._lock:
            if resolved_id in self._active_run_ids():
                raise ValueError(
                    f"run {resolved_id} already has a job in progress; wait for it to finish"
                )
            if not resume and run_dir.exists():
                raise ValueError(f"run already exists: {resolved_id}")
            if resume and not run_dir.is_dir():
                raise ValueError(f"cannot resume: run does not exist: {resolved_id}")
            if resume and fcntl is not None:
                # Cross-process guard: fail fast when another process holds the run lock.
                lock_probe = self.runs_root / ".locks" / f"{resolved_id}.lock"
                if lock_probe.exists():
                    with lock_probe.open("a+") as probe:
                        try:
                            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
                        except BlockingIOError as exc:
                            raise ValueError(
                                f"run {resolved_id} is already being processed by another process"
                            ) from exc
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
            cancel = threading.Event()
            self._cancel_events[job.job_id] = cancel
            job.progress = {"stage": "queued", "phase": "queued"}
            thread = threading.Thread(
                target=self._execute,
                args=(job, config, split, resume),
                name=f"videocap-job-{job.job_id}",
                daemon=True,
            )
            self._threads[job.job_id] = thread
            thread.start()
            return self._summary(job)

    def _execute(self, job: Job, config: Config, split: str | None, resume: bool = False) -> None:
        try:
            with _run_lock(self.runs_root / job.run_id):
                self._execute_locked(job, config, split, resume)
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
            self._cancel_events.pop(job.job_id, None)
            self._persist(job)

    def _execute_locked(
        self, job: Job, config: Config, split: str | None, resume: bool = False
    ) -> None:
        api = self._api_module()
        cancel = self._cancel_events.get(job.job_id)
        if cancel is not None and cancel.is_set():
            job.status = "cancelled"
            job.progress = {**job.progress, "phase": "cancelled"}
            self._persist(job)
            return
        job.status = "running"
        job.progress = {**job.progress, "phase": "running"}
        self._persist(job)
        try:
            handle = api.run_pipeline(
                job.manifest_path,
                config,
                output_root=self.runs_root,
                run_id=job.run_id,
                split=split,
                resume=resume,
                verify_durations=False,
                should_stop=cancel.is_set if cancel is not None else None,
            )
            summary = handle.summary
            if summary.get("interrupted") or (cancel is not None and cancel.is_set()):
                job.status = "cancelled"
            else:
                job.status = "done"
                if summary.get("failed"):
                    job.status = "done_with_failures"
            job.progress = {
                **job.progress,
                "phase": "cancelled" if job.status == "cancelled" else "done",
                "succeeded": summary.get("succeeded", 0),
                "failed": summary.get("failed", 0),
                "videos": summary.get("videos", 0),
            }
            # Keep the resolved manifest next to the run for the media endpoint.
            snapshots = handle.run_dir / "input_manifest.jsonl"
            if not snapshots.exists() and job.manifest_path.is_file():
                snapshots.write_bytes(job.manifest_path.read_bytes())
        except Exception as exc:  # surfaced in the UI job list
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
            job.progress = {**job.progress, "phase": "failed"}
        finally:
            self._cancel_events.pop(job.job_id, None)
        self._persist(job)

    def start_qa(
        self,
        *,
        run_id: str,
        qa_root: Path,
        config_document: dict[str, Any] | None,
        generated_questions: int,
        review_config: dict[str, Any] | None,
        include_choices: bool = True,
    ) -> dict[str, Any]:
        """Start an LLM QA generation/review job for an existing run in the background."""

        with self._lock:
            if run_id in self._active_run_ids():
                raise ValueError(
                    f"run {run_id} already has a job in progress; wait for it to finish"
                )
            run_dir = self.runs_root / run_id
            if not run_dir.is_dir():
                raise ValueError(f"run does not exist: {run_id}")
            job = Job(
                job_id=uuid.uuid4().hex[:12],
                run_id=run_id,
                manifest_path=run_dir / "annotations.jsonl",
                status="queued",
                operation="qa",
            )
            job.progress = {"stage": "queued", "phase": "queued"}
            self._jobs[job.job_id] = job
            self._persist(job)
            self._cancel_events[job.job_id] = threading.Event()
            thread = threading.Thread(
                target=self._execute_qa,
                args=(
                    job,
                    qa_root,
                    config_document,
                    generated_questions,
                    review_config,
                    include_choices,
                ),
                name=f"videocap-qa-{job.job_id}",
                daemon=True,
            )
            self._threads[job.job_id] = thread
            thread.start()
            return self._summary(job)

    def _execute_qa(
        self,
        job: Job,
        qa_root: Path,
        config_document: dict[str, Any] | None,
        generated_questions: int,
        review_config: dict[str, Any] | None,
        include_choices: bool,
    ) -> None:
        api = self._api_module()
        cancel = self._cancel_events.get(job.job_id)
        if cancel is not None and cancel.is_set():
            job.status = "cancelled"
            job.progress = {"stage": "queued", "phase": "cancelled"}
            self._persist(job)
            return
        job.status = "running"
        job.progress = {"stage": "running", "phase": "running"}
        self._persist(job)
        run = self.runs_root / job.run_id
        try:
            config = Config.from_dict(config_document) if config_document else None
            review_config_obj = Config.from_dict(review_config) if review_config else None
            report_dir = run / "qa_reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            review_token = (
                hashlib.sha256(json.dumps(review_config, sort_keys=True).encode()).hexdigest()[:10]
                if review_config
                else "none"
            )
            report_path = report_dir / f"qa-report__{review_token}__g{generated_questions}.json"
            # Keep the latest QA job pointer for the UI; older reports stay for auditing.
            qa_run_dir = Path(qa_root) / f"run__{job.run_id}__{job.job_id[:8]}"
            effective_records, _revs = self._effective_annotations(run)
            qa_input = run / f"qa_input__{job.job_id}.jsonl"
            from videocap.io import atomic_write_jsonl as _awj

            _awj(qa_input, effective_records)
            result = api.generate_qa(
                qa_input,
                output=run / "qa.jsonl",
                config=config,
                report=report_path if review_config_obj is not None else None,
                include_choices=include_choices,
                generated_questions=generated_questions,
                output_root=qa_run_dir,
                run_id="run",
                resume=False,
                review_config=review_config_obj,
                should_stop=cancel.is_set if cancel is not None else None,
            )
            state = {
                "job_id": job.job_id,
                "created_at": job.created_at,
                "report": str(report_path) if review_config_obj is not None else None,
                "review_requested": review_config_obj is not None,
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
            self._cancel_events.pop(job.job_id, None)
        self._persist(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Request cooperative cancellation of a queued or running job."""

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status not in {"queued", "running"}:
                return self._summary(job)
            event = self._cancel_events.get(job_id)
            if event is not None:
                event.set()
            if job.status == "queued":
                job.status = "cancelled"
            job.progress = {**job.progress, "phase": "cancelling"}
        self._persist(job)
        return self._summary(job)

    def _persist(self, job: Job) -> None:
        payload = {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "manifest_path": str(job.manifest_path),
            "operation": job.operation,
            "status": job.status,
            "error": job.error,
            "created_at": job.created_at,
            "progress": job.progress,
        }
        name = "ui_qa_job.json" if job.operation == "qa" else "ui_job.json"
        run_dir = self.runs_root / job.run_id
        if (
            job.operation == "annotate"
            and run_dir.name not in self._existing_run_ids()
            and not run_dir.is_dir()
        ):
            # Never create a new run directory from _persist: run() requires a brand-new
            # target directory and creates it itself.
            return
        try:
            atomic_write_json(run_dir / name, payload)
        except OSError:
            pass
        if job.status not in {"queued", "running"}:
            self._prune_finished()
        if self._on_change is not None and (
            job.operation != "annotate" or job.status != "queued" or run_dir.is_dir()
        ):
            self._on_change()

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
        **(_load_json(run_dir / "progress.json") or {}),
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

    def list_runs(self, job_status: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        """List run directories; ``job_status`` maps run_id to a live job status."""

        statuses = job_status or {}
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
        """Video ids in ``run_id`` with a run-scoped QA cache entry matching the record.

        Entries are looked up under ``qa_dir/<run_id>/<video_id>.json`` and validated by
        their saved source hash; stale or other-run entries do not count.
        """

        ready: list[str] = []
        effective, _revisions = self.effective_annotations(run_id)
        for record in effective:
            video_id = str(record["video_id"])
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", video_id):
                continue
            path = qa_dir / run_id / f"{video_id}.json"
            data = _load_json(path)
            if data is None:
                continue
            if data.get("source_sha256") == _digest(record):
                ready.append(video_id)
        return ready

    def revisions_path(self, run_id: str) -> Path:
        return self._dir(run_id) / "revisions.jsonl"

    def load_revisions(self, run_id: str) -> dict[str, dict[str, Any]]:
        revisions = {}
        for revision in _read_jsonl(self.revisions_path(run_id)):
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
        """Append an immutable revision lineage entry; original annotations stay untouched.

        ``expected_revision`` (optimistic concurrency): when provided it must equal the
        current revision count for the video, otherwise a conflict error is raised.
        """

        run_dir = self._dir(run_id)
        with _run_lock(run_dir):
            return self._save_revision_locked(run_dir, run_id, record, expected_revision)

    def _save_revision_locked(
        self, run_dir: Path, run_id: str, record: Mapping[str, Any], expected_revision: int | None
    ) -> dict[str, Any]:
        from videocap.io import atomic_write_jsonl
        from videocap.schema import validate_record

        original = None
        for item in self.run_detail(run_id)["annotations"]:
            if item["video_id"] == record.get("video_id"):
                original = item
                break
        if original is None:
            raise ValueError(f"video {record.get('video_id')!r} has no annotation in run {run_id}")
        video_id = str(record["video_id"])
        attempts = [
            item
            for item in _read_jsonl(run_dir / "edit_attempts.jsonl")
            if item.get("video_id") == video_id
        ]
        if expected_revision is not None and expected_revision != len(attempts):
            raise RevisionConflict(
                f"video {video_id!r} is at revision {len(attempts)}, expected {expected_revision}"
            )
        revision_number = len(attempts) + 1
        payload: dict[str, Any] = {
            "schema_version": "videocap-revision/v0.1",
            "run_id": run_id,
            "video_id": video_id,
            "revision": revision_number,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_sha256": _digest(original),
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
            [*attempts, {"video_id": video_id, "number": revision_number}],
        )
        atomic_write_jsonl(
            run_dir / "revisions.jsonl",
            [*_read_jsonl(run_dir / "revisions.jsonl"), payload],
        )
        return {key: payload[key] for key in ("video_id", "revision")}

    def effective_annotations(
        self, run_id: str
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Annotations with saved human revisions applied, plus the revision index."""

        base = self.run_detail(run_id)["annotations"]
        revisions = self.load_revisions(run_id)
        result: list[dict[str, Any]] = []
        for record in base:
            revision = revisions.get(str(record["video_id"]))
            result.append(revision["record"] if revision is not None else record)
        return result, revisions

    def export(self, run_id: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        run_dir = self._dir(run_id)
        config = _load_json(run_dir / "config.json") or {}
        primary = config.get("pipeline", {}).get("output_name", "annotations.jsonl")
        effective, _revisions = self.effective_annotations(run_id)
        return (
            primary,
            effective,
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
