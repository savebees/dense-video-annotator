"""Run orchestration and provenance artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from videocap.config import Config
from videocap.dataset import manifest_sha256
from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.pipeline import PipelineStageError, VideoCap
from videocap.schema import validate_record
from videocap.structured import VideoSample


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    summary: Mapping[str, Any]


def _git_state() -> tuple[str | None, bool]:
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if commit.returncode:
        return None, False
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return commit.stdout.strip(), bool(status.stdout.strip())


def _run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"videocap__{timestamp}__{uuid.uuid4().hex[:8]}"


def _describe_failure(sample: VideoSample, exc: Exception) -> dict[str, Any]:
    """Record the failing stage and the innermost error without losing provenance."""

    stage: str | None = None
    cause: BaseException = exc
    while isinstance(cause, PipelineStageError):
        stage = cause.stage
        cause = cause.cause
    return {
        "video_id": sample.video_id,
        "stage": stage or "unknown",
        "error_type": type(cause).__name__,
        "message": str(cause) or type(cause).__name__,
    }


def summarize_failures(failures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return failure counts grouped by stage and by error type."""

    stages: dict[str, int] = {}
    errors: dict[str, int] = {}
    for failure in failures:
        stage = str(failure.get("stage") or "unknown")
        error = str(failure.get("error_type") or "Error")
        stages[stage] = stages.get(stage, 0) + 1
        errors[error] = errors.get(error, 0) + 1
    return {
        "by_stage": dict(sorted(stages.items())),
        "by_error_type": dict(sorted(errors.items())),
    }


def _load_annotations(path: Path) -> list[Mapping[str, Any]]:
    if not path.exists():
        return []
    records: list[Mapping[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid annotation record at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"annotation record at {path}:{line_number} must be an object")
            validate_record(record)
            records.append(record)
    return records


def _archive_stage_dir(run_dir: Path, sample_dir: Path) -> Path:
    """Move a failed attempt aside so the retry can start from a clean directory."""

    archive_root = run_dir / "attempts"
    archive_root.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{sample_dir.name}__{stamp}"
    archive = archive_root / stem
    counter = 1
    while archive.exists():
        archive = archive_root / f"{stem}-{counter}"
        counter += 1
    sample_dir.rename(archive)
    return archive


def run(
    pipeline: VideoCap,
    samples: Sequence[VideoSample],
    config: Config,
    manifest_path: str | Path,
    output_root: str | Path,
    *,
    run_id: str | None = None,
    resume: bool = False,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    if resume and run_id is None:
        raise ValueError("resume requires an explicit run_id")
    resolved_id = run_id or _run_id()
    if Path(resolved_id).name != resolved_id:
        raise ValueError("run_id must be a plain directory name")
    run_dir = Path(output_root).expanduser().resolve() / resolved_id
    stages_dir = run_dir / "stages"
    config_document = config.to_dict()
    config_json = json.dumps(config_document, sort_keys=True, separators=(",", ":"))
    config_sha256 = hashlib.sha256(config_json.encode()).hexdigest()
    manifest_sha256_value = manifest_sha256(manifest_path)

    completed: dict[str, Mapping[str, Any]] = {}
    if resume:
        manifest_file = run_dir / "manifest.json"
        if not manifest_file.is_file():
            raise ValueError(f"cannot resume: missing run manifest: {manifest_file}")
        previous = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(previous, Mapping) or not isinstance(previous.get("dataset"), Mapping):
            raise ValueError("cannot resume: run manifest is not a valid run document")
        if previous["dataset"].get("sha256") != manifest_sha256_value:
            raise ValueError("cannot resume: manifest sha256 does not match the original run")
        if previous["dataset"].get("videos") != len(samples):
            raise ValueError("cannot resume: sample count does not match the original run")
        if previous.get("config_sha256") != config_sha256:
            raise ValueError("cannot resume: config does not match the original run")
        stages_dir.mkdir(parents=True, exist_ok=True)
        expected = {sample.video_id: sample for sample in samples}
        for record in _load_annotations(run_dir / config.pipeline.output_name):
            video_id = record["video_id"]
            if video_id not in expected:
                raise ValueError(f"cannot resume: annotation references unknown video {video_id!r}")
            if video_id in completed:
                raise ValueError(f"cannot resume: duplicate annotation for video {video_id!r}")
            if record["duration_ms"] != expected[video_id].duration_ms:
                raise ValueError(f"cannot resume: duration mismatch for video {video_id!r}")
            completed[video_id] = record
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        stages_dir.mkdir()
        git_commit, git_dirty = _git_state()
        manifest = {
            "schema_version": "videocap-run/v0.1",
            "run_id": resolved_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "videocap_version": pipeline.version,
            "dataset": {
                "manifest": Path(manifest_path).name,
                "sha256": manifest_sha256_value,
                "videos": len(samples),
            },
            "config_sha256": config_sha256,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        }
        atomic_write_json(run_dir / "manifest.json", manifest)
        atomic_write_json(run_dir / "config.json", config_document)

    started = time.perf_counter()
    failures: dict[str, Mapping[str, Any]] = {}
    progress_document: dict[str, Any] = {
        "run_id": resolved_id,
        "videos": len(samples),
        "succeeded": len(completed),
        "failed": len(failures),
        "phase": "running",
    }

    def write_progress() -> None:
        if on_progress is not None:
            on_progress(dict(progress_document))
        atomic_write_json(run_dir / "progress.json", progress_document)

    def set_progress(**fields: Any) -> None:
        progress_document.update(fields)
        write_progress()

    def write_results() -> None:
        atomic_write_jsonl(
            run_dir / config.pipeline.output_name,
            (completed[sample.video_id] for sample in samples if sample.video_id in completed),
        )
        atomic_write_jsonl(
            run_dir / "failures.jsonl",
            (failures[sample.video_id] for sample in samples if sample.video_id in failures),
        )

    # Expose stage transitions from the pipeline through progress.json for the UI.
    def stage_hook(stage: str, details: Mapping[str, Any]) -> None:
        set_progress(
            stage=stage,
            current_video=details.get("video_id", progress_document.get("current_video")),
            stage_details=dict(details),
        )

    if hasattr(pipeline, "progress_hook"):
        pipeline.progress_hook = stage_hook
    if hasattr(pipeline, "should_stop"):
        pipeline.should_stop = should_stop
    cancelled = False
    set_progress(phase="running", stage="starting", current_video=None)
    for sample in samples:
        if sample.video_id in completed:
            continue
        if should_stop is not None and should_stop():
            cancelled = True
            break
        sample_dir = stages_dir / sample.video_id
        if sample_dir.exists():
            _archive_stage_dir(run_dir, sample_dir)
        set_progress(
            current_video=sample.video_id,
            stage="video_start",
            stage_details={},
            videos=len(samples),
            succeeded=len(completed),
            failed=len(failures),
        )
        try:
            record = pipeline.process(sample, sample_dir)
            completed[sample.video_id] = record
            failures.pop(sample.video_id, None)
        except Exception as exc:
            cause = exc
            while isinstance(cause, PipelineStageError) and cause.cause is not None:
                cause = cause.cause  # type: ignore[assignment]
            if isinstance(cause, InterruptedError):
                cancelled = True
                break
            failure = _describe_failure(sample, exc)
            failures[sample.video_id] = failure
            sample_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(sample_dir / "failure.json", failure)
        set_progress(
            succeeded=len(completed), failed=len(failures), stage="video_done", stage_details={}
        )
        write_results()

    write_results()
    ordered_failures = [
        failures[sample.video_id] for sample in samples if sample.video_id in failures
    ]
    failure_summary = summarize_failures(ordered_failures)
    summary = {
        "run_id": resolved_id,
        "videos": len(samples),
        "succeeded": len(completed),
        "failed": len(failures),
        "duration_sec": round(time.perf_counter() - started, 3),
        "failures": failure_summary,
    }
    if cancelled:
        summary["interrupted"] = True
    set_progress(phase="cancelled" if cancelled else "done", stage="done", current_video=None)
    atomic_write_json(run_dir / "summary.json", summary)
    return RunResult(run_dir, summary)


__all__ = ["RunResult", "run", "summarize_failures"]
