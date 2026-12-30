"""Local-first web interface for VideoCap.

A dependency-free WSGI application: the browser lists and starts annotation runs,
watches progress, browses annotations on a timeline, plays the source video,
generates template or LLM QA and triggers LLM answer review. Jobs run in background
threads backed by the same run directories and Python API as the CLI.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from videocap.config import Config
from videocap.io import atomic_write_json
from videocap.jobs import JobManager, RevisionConflict, RunBrowser
from videocap.qa import build_qa_record
from videocap.schema import validate_qa_record

STATIC_DIR = Path(__file__).parent / "ui_static"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MAX_BODY_BYTES = 5 * 1024 * 1024
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


def _digest(document: Any) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


class QAStore:
    """Run-scoped deterministic QA cache.

    Files live under ``<qa_root>/<run_id>/<video_id>.json`` and are valid only while
    the saved ``source_sha256`` still matches the annotation record. Different runs
    never share an entry, and re-annotated videos rebuild automatically.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, run_id: str, video_id: str) -> Path:
        if not _SAFE_ID.match(run_id):
            raise ValueError("invalid run id")
        if not _SAFE_ID.match(video_id):
            raise ValueError("invalid video id")
        return self.root / run_id / f"{video_id}.json"

    def get(self, run_id: str, record: Mapping[str, Any]) -> dict[str, Any] | None:
        video_id = str(record.get("video_id"))
        if not _SAFE_ID.match(video_id):
            return None
        path = self.path(run_id, video_id)
        if not path.is_file():
            return None
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(document, dict):
            return None
        if document.get("source_sha256") != _digest(record):
            return None
        return document

    def build(self, run_id: str, record: Mapping[str, Any]) -> dict[str, Any]:
        cached = self.get(run_id, record)
        if cached is not None:
            return cached
        document = build_qa_record(record)
        document["source_sha256"] = _digest(record)
        validate_qa_record(document)
        with self._lock:
            atomic_write_json(self.path(run_id, str(record["video_id"])), document)
        return document

    def ready(self, run_id: str, record: Mapping[str, Any]) -> bool:
        return self.get(run_id, record) is not None


class AppState:
    def __init__(
        self,
        runs_root: str | Path = "runs",
        qa_root: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.qa_root = Path(qa_root).expanduser().resolve() if qa_root else self.runs_root / "_qa"
        self.config_path = Path(config_path).expanduser().resolve() if config_path else None
        # Empty token means local-only mode: only loopback Host headers and no cross-origin
        # requests are accepted. A token enables authenticated access (e.g. --host 0.0.0.0).
        self.access_token: str = os.environ.get("VIDEOCAP_UI_TOKEN", "")
        self.allowed_hosts: set[str] = set()
        self._subscribe_lock = threading.Lock()
        self._subscribers: list[threading.Event] = []
        self.jobs = JobManager(self.runs_root, on_change=self.notify)
        self.browser = RunBrowser(self.runs_root)
        self.qa = QAStore(self.qa_root)
        self.qa_dir = self.qa_root
        self._qa_lock = threading.Lock()

    def notify(self) -> None:
        """Wake every waiting Server-Sent Events stream after a state change."""

        with self._subscribe_lock:
            for event in self._subscribers:
                event.set()

    def wait_changed(self, timeout: float = 15.0) -> None:
        event = threading.Event()
        with self._subscribe_lock:
            self._subscribers.append(event)
        try:
            event.wait(timeout)
        finally:
            with self._subscribe_lock:
                if event in self._subscribers:
                    self._subscribers.remove(event)


def _json_response(start_response, status: int, payload: Any) -> list[bytes]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    start_response(
        f"{status} {HTTPStatus(status).phrase}",
        [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body)))],
    )
    return [body]


def _error(message: str, status: int = 400) -> dict[str, Any]:
    return {"error": message, "status": status}


def _runs_snapshot(state: AppState) -> dict[str, Any]:
    jobs = state.jobs.list_jobs()
    by_run = {job["run_id"]: job for job in jobs if job.get("operation", "annotate") == "annotate"}
    runs = state.browser.list_runs({run_id: job["status"] for run_id, job in by_run.items()})
    for run in runs:
        job = by_run.get(run["run_id"])
        if job:
            run["job"] = job
    active = [job for job in jobs if job["status"] in {"queued", "running"}]
    return {"runs": runs, "active_jobs": len(active)}


def _read_body(environ: Mapping[str, Any]) -> Any:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError as exc:
        raise ValueError("invalid Content-Length") from exc
    if length < 0 or length > _MAX_BODY_BYTES:
        raise ValueError(f"request body too large (limit {_MAX_BODY_BYTES} bytes)")
    raw = environ["wsgi.input"].read(length) if length else b""
    try:
        return json.loads(raw.decode("utf-8")) if raw else {}
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid JSON body: {exc}") from exc


def _host_without_port(header: str) -> str:
    value = (header or "").strip().lower()
    if value.startswith("["):  # IPv6 literal
        return value.split("]", 1)[0] + "]"
    return value.split(":", 1)[0]


def _request_token(environ: Mapping[str, Any], query: Mapping[str, list[str]]) -> str:
    header = environ.get("HTTP_X_VIDEOCAP_TOKEN")
    if header:
        return str(header)
    supplied = query.get("token")
    if supplied:
        return supplied[0]
    authorization = str(environ.get("HTTP_AUTHORIZATION", ""))
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _security_check(
    state: AppState, environ: Mapping[str, Any], path: str, query: Mapping[str, list[str]]
) -> tuple[int, str] | None:
    """Return (status, message) when a request must be rejected."""

    host = (environ.get("HTTP_HOST") or "").strip().lower()
    host_name = _host_without_port(host)
    allowed = state.allowed_hosts or _LOCAL_HOSTS
    if host and host_name not in allowed and host not in state.allowed_hosts:
        return 403, f"host {host!r} is not allowed"
    if state.access_token:
        supplied = _request_token(environ, query)
        if not secrets.compare_digest(supplied.encode("utf-8"), state.access_token.encode("utf-8")):
            return 401, "missing or invalid access token"
    origin = environ.get("HTTP_ORIGIN") or ""
    if origin == "null":
        return 403, "opaque-origin requests are not allowed"
    if origin:
        origin_host = urlparse(str(origin)).hostname or ""
        origin_host = (
            f"[{origin_host}]"
            if ":" in origin_host and not origin_host.startswith("[")
            else origin_host
        )
        if (
            origin_host != host_name
            and origin_host not in allowed
            and origin_host not in _LOCAL_HOSTS
        ):
            return 403, f"cross-origin request from {origin!r} is not allowed"
        if origin_host == host_name and host_name not in allowed and host_name not in _LOCAL_HOSTS:
            return 403, f"host {host_name!r} is not allowed"
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        return 400, "invalid Content-Length"
    if length > _MAX_BODY_BYTES:
        return 413, "request body too large"
    return None


def _make_wsgi(state: AppState) -> Callable[..., Any]:
    def app(environ: Mapping[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = urlparse(environ.get("PATH_INFO", "/")).path
        query = parse_qs(environ.get("QUERY_STRING", ""))
        rejection = _security_check(state, environ, path, query)
        if rejection is not None:
            return _json_response(start_response, rejection[0], _error(rejection[1], rejection[0]))

        def respond(status: int, payload: Any) -> list[bytes]:
            return _json_response(start_response, status, payload)

        try:
            if method == "GET" and path == "/":
                return _serve_static(start_response, "index.html")
            if method == "GET" and path.startswith("/static/"):
                name = path.removeprefix("/static/")
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                    return respond(400, _error("invalid static path"))
                return _serve_static(start_response, name)

            if method == "GET" and path == "/api/config/defaults":
                return respond(200, _default_config_document(state.config_path))

            if method == "GET" and path == "/api/providers":
                from videocap.providers import preset_table

                return respond(200, {"providers": preset_table()})

            match = re.fullmatch(r"/api/providers/([^/]+)", path)
            if match and method == "GET":
                from videocap.providers import get_preset

                try:
                    preset = get_preset(match.group(1))
                except ValueError as exc:
                    return respond(404, _error(str(exc), 404))
                return respond(
                    200,
                    {
                        "name": preset.name,
                        "label": preset.label,
                        "kind": preset.kind,
                        "config": preset.config_document(),
                        "notes": preset.notes,
                    },
                )

            if method == "GET" and path == "/api/config/source":
                path_used = state.config_path
                return respond(
                    200,
                    {
                        "source": "(--config) " + str(path_used)
                        if path_used
                        else "package default",
                        "path": str(path_used) if path_used else None,
                    },
                )

            if method == "POST" and path == "/api/config/validate":
                document = _read_body(environ)
                try:
                    parsed = Config.from_dict(document)
                    from videocap.providers import validate_provider_fields

                    warnings = validate_provider_fields(parsed)
                    resolved = parsed.to_dict()
                except Exception as exc:
                    return respond(400, _error(f"{type(exc).__name__}: {exc}"))
                return respond(200, {"config": resolved, "warnings": warnings})

            if method == "POST" and path == "/api/manifest":
                body = _read_body(environ)
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                videos = body.get("videos")
                if (
                    not isinstance(videos, list)
                    or not videos
                    or not all(isinstance(v, str) for v in videos)
                ):
                    return respond(400, _error("videos must be a non-empty list of file paths"))
                try:
                    import tempfile

                    from scripts.create_manifest import build_manifest

                    split = body.get("split")
                    with tempfile.TemporaryDirectory() as tmp:
                        out = Path(tmp) / "manifest.jsonl"
                        build_manifest(
                            videos, out, split=split if isinstance(split, str) and split else None
                        )
                        manifest_text = out.read_text(encoding="utf-8")
                except Exception as exc:
                    return respond(400, _error(f"{type(exc).__name__}: {exc}"))
                return respond(200, {"manifest": manifest_text})

            if method == "GET" and path == "/api/runs":
                return respond(200, _runs_snapshot(state))

            if method == "GET" and path == "/api/qa-summary":
                from videocap.aggregate import aggregate_qa_reports

                runs = [state.browser._dir(unquote(run_id)) for run_id in (query.get("run") or [])]
                if not runs:
                    runs = [
                        state.browser._dir(item["run_id"]) for item in _runs_snapshot(state)["runs"]
                    ]
                try:
                    return respond(200, aggregate_qa_reports(runs))
                except (FileNotFoundError, ValueError) as exc:
                    return respond(
                        404 if isinstance(exc, FileNotFoundError) else 400, _error(str(exc))
                    )

            match = re.fullmatch(r"/api/runs/([^/]+)", path)
            if match and method == "GET":
                run_id = match.group(1)
                detail = state.browser.run_detail(run_id)
                detail["media"] = {
                    video_id: f"/api/runs/{quote(run_id)}/media/{quote(video_id)}"
                    for video_id in state.browser.media_index(run_id)
                }
                detail["qa_ready"] = state.browser.qa_ready(run_id, state.qa_dir)
                detail["qa"] = _qa_status(state, run_id)
                effective, revisions = state.browser.effective_annotations(run_id)
                detail["annotations_original"] = detail["annotations"]
                detail["annotations"] = effective
                detail["revisions"] = {
                    key: {"revision": val.get("revision"), "created_at": val.get("created_at")}
                    for key, val in revisions.items()
                }
                return respond(200, detail)

            match = re.fullmatch(r"/api/runs/([^/]+)/media/([^/]+)", path)
            if match and method in {"GET", "HEAD"}:
                video_path = state.browser.video_file(match.group(1), match.group(2))
                return _serve_file(environ, start_response, video_path, head_only=method == "HEAD")

            match = re.fullmatch(r"/api/runs/([^/]+)/export", path)
            if match and method == "GET":
                run_id = match.group(1)
                state.browser.run_detail(run_id)
                fmt = (query.get("format") or ["json"])[0]
                primary, annotations, failures = state.browser.export(run_id)
                _effective, revisions = state.browser.effective_annotations(run_id)
                if fmt == "csv":
                    fields = [
                        "video_id",
                        "schema_version",
                        "duration_ms",
                        "split",
                        "captions",
                        "events",
                        "revision",
                    ]
                    buffer = io.StringIO()
                    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                    for record in annotations:
                        writer.writerow(
                            {
                                "video_id": record.get("video_id", ""),
                                "schema_version": record.get("schema_version", ""),
                                "duration_ms": record.get("duration_ms", ""),
                                "split": record.get("split", ""),
                                "captions": json.dumps(
                                    record.get("captions", {}), ensure_ascii=False
                                ),
                                "events": json.dumps(record.get("events", []), ensure_ascii=False),
                                "revision": revisions.get(record["video_id"], {}).get(
                                    "revision", 0
                                ),
                            }
                        )
                    body = buffer.getvalue().encode("utf-8")
                    start_response(
                        "200 OK",
                        [
                            ("Content-Type", "text/csv; charset=utf-8"),
                            ("Content-Disposition", f'attachment; filename="{run_id}.csv"'),
                            ("Content-Length", str(len(body))),
                        ],
                    )
                    return [body]
                if fmt != "json":
                    return respond(
                        400, _error(f"unsupported export format: {fmt!r} (use json or csv)")
                    )
                return respond(
                    200,
                    {
                        "annotations": annotations,
                        "failures": failures,
                        "primary_output": primary,
                        "revisions": {
                            key: {
                                "revision": value["revision"],
                                "created_at": value.get("created_at"),
                                "source_sha256": value.get("source_sha256"),
                            }
                            for key, value in revisions.items()
                        },
                    },
                )

            match = re.fullmatch(r"/api/runs/([^/]+)/revisions", path)
            if match and method == "GET":
                run_id = match.group(1)
                state.browser._dir(run_id)
                _effective, revisions = state.browser.effective_annotations(run_id)
                from videocap.revisions import run_history

                history = run_history(state.browser._dir(run_id))
                for video in history["videos"]:
                    for entry in video["history"]:
                        entry.pop("diff", None)
                return respond(200, {"revisions": revisions, "history": history})

            match = re.fullmatch(r"/api/runs/([^/]+)/videos/([^/]+)/revisions/([0-9]+)/diff", path)
            if match and method == "GET":
                from videocap.revisions import video_diff

                run_dir = state.browser._dir(match.group(1))
                video_id = unquote(match.group(2))
                revision = int(match.group(3))
                source = (query.get("from") or ["previous"])[0]
                try:
                    if source == "previous":
                        start = None
                    elif source == "original":
                        start = 0
                    else:
                        start = int(source)
                except ValueError:
                    return respond(
                        400, _error("from must be previous, original or a revision number")
                    )
                try:
                    return respond(
                        200, video_diff(run_dir, video_id, revision, from_revision=start)
                    )
                except KeyError:
                    return respond(404, _error("unknown revision or video", 404))

            match = re.fullmatch(r"/api/runs/([^/]+)/videos/([^/]+)/revisions", path)
            if match and method == "PUT":
                run_id = match.group(1)
                video_id = unquote(match.group(2))
                state.browser.run_detail(run_id)
                body = _read_body(environ)
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                current, revisions = state.browser.effective_annotations(run_id)
                original = next((r for r in current if r.get("video_id") == video_id), None)
                pure = next(
                    (
                        r
                        for r in state.browser.run_detail(run_id)["annotations"]
                        if r["video_id"] == video_id
                    ),
                    None,
                )
                if pure is None:
                    return respond(
                        404, _error(f"no annotation for {video_id!r} in run {run_id}", 404)
                    )
                base = original or pure
                captions = body.get("captions")
                events = body.get("events")
                if captions is None and events is None:
                    return respond(400, _error("captions or events is required"))
                candidate = {
                    "schema_version": pure.get("schema_version", "videocap/v0.2"),
                    "video_id": video_id,
                    "duration_ms": pure["duration_ms"],
                    "captions": dict(captions) if captions is not None else dict(base["captions"]),
                    "events": list(events) if events is not None else list(base["events"]),
                }
                split = pure.get("split")
                if isinstance(split, str) and split:
                    candidate["split"] = split
                expected = body.get("expected_revision")
                if expected is not None and (
                    isinstance(expected, bool) or not isinstance(expected, int) or expected < 0
                ):
                    return respond(400, _error("expected_revision must be a non-negative integer"))
                try:
                    saved = state.browser.save_revision(
                        run_id, candidate, expected_revision=expected
                    )
                except RevisionConflict as exc:
                    return respond(409, _error(str(exc), 409))
                except Exception as exc:
                    return respond(400, _error(f"{type(exc).__name__}: {exc}"))
                state.notify()
                return respond(200, saved)

            if method == "POST" and path == "/api/jobs":
                body = _read_body(environ)
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                manifest_text = body.get("manifest")
                if not isinstance(manifest_text, str) or not manifest_text.strip():
                    return respond(400, _error("manifest JSONL is required"))
                config_document = body.get("config")
                if config_document is None:
                    config_document = _default_config_document(state.config_path)
                if not isinstance(config_document, dict):
                    return respond(400, _error("config must be an object"))
                try:
                    split = body.get("split") or None
                    started = state.jobs.create(
                        manifest_bytes=manifest_text.encode("utf-8"),
                        config_document=config_document,
                        split=split.strip() if isinstance(split, str) else None,
                        run_id=body.get("run_id") or None,
                        base_dir=body.get("base_dir") or None,
                    )
                except Exception as exc:
                    return respond(400, _error(f"{type(exc).__name__}: {exc}"))
                state.notify()
                return respond(202, started)

            match = re.fullmatch(r"/api/jobs/([^/]+)", path)
            if match and method == "GET":
                try:
                    job = state.jobs.get(match.group(1))
                except KeyError:
                    return respond(404, _error("job not found", 404))
                return respond(200, job)

            match = re.fullmatch(r"/api/jobs/([^/]+)/cancel", path)
            if match and method == "POST":
                try:
                    job = state.jobs.cancel(match.group(1))
                except KeyError:
                    return respond(404, _error("job not found", 404))
                state.notify()
                return respond(200, job)

            if method == "POST" and path == "/api/jobs/resume":
                body = _read_body(environ)
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                run_id = str(body.get("run_id", ""))
                try:
                    run_dir = state.browser._dir(run_id)
                    job_info = _load_json(run_dir / "ui_job.json")
                    config = _load_json(run_dir / "config.json")
                    manifest = _load_json(run_dir / "manifest.json")
                    if not job_info or not config or not manifest:
                        return respond(
                            400, _error("run was not created by the UI or is missing files")
                        )
                    snapshot = run_dir / "input_manifest.jsonl"
                    if not snapshot.is_file():
                        return respond(
                            400, _error("input manifest snapshot is missing; use the CLI")
                        )
                    job = state.jobs.create(
                        manifest_bytes=snapshot.read_bytes(),
                        config_document=config,
                        run_id=run_id,
                        resume=True,
                    )
                except ValueError as exc:
                    return respond(400, _error(str(exc)))
                state.notify()
                return respond(202, job)

            match = re.fullmatch(r"/api/runs/([^/]+)/qa", path)
            if match and method == "POST":
                run_id = match.group(1)
                detail = state.browser.run_detail(run_id)
                results = [state.qa.build(run_id, record) for record in detail["annotations"]]
                return respond(200, {"qa": results})

            match = re.fullmatch(r"/api/runs/([^/]+)/qa-job", path)
            if match and method == "POST":
                run_id = match.group(1)
                body = _read_body(environ)
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                review_config = body.get("review_config")
                if review_config is not None and not isinstance(review_config, dict):
                    return respond(400, _error("review_config must be an object"))
                config_document = body.get("config")
                if config_document is not None and not isinstance(config_document, dict):
                    return respond(400, _error("config must be an object"))
                generated = body.get("generated_questions", 4)
                if not isinstance(generated, int) or isinstance(generated, bool) or generated < 1:
                    return respond(400, _error("generated_questions must be a positive integer"))
                try:
                    state.browser._dir(run_id)  # 404/400 before dispatch for unknown runs
                    job = state.jobs.start_qa(
                        run_id=run_id,
                        qa_root=state.qa_root,
                        config_document=config_document,
                        generated_questions=generated,
                        review_config=review_config,
                        include_choices=body.get("include_choices", True) is not False,
                    )
                except ValueError as exc:
                    return respond(400, _error(str(exc)))
                state.notify()
                return respond(202, job)

            match = re.fullmatch(r"/api/runs/([^/]+)/qa-report", path)
            if match and method == "GET":
                state.browser._dir(match.group(1))
                _selection, report_path = state.jobs.latest_qa_report(match.group(1))
                report = _load_json(report_path) if report_path is not None else None
                if report is None:
                    return respond(
                        404, _error("no QA report for the latest QA job of this run", 404)
                    )
                return respond(200, report)

            match = re.fullmatch(r"/api/runs/([^/]+)/qa-status", path)
            if match and method == "GET":
                return respond(200, _qa_status(state, match.group(1)))

            match = re.fullmatch(r"/api/videos/([^/]+)/qa", path)
            if match and method == "GET":
                video_id = unquote(match.group(1))
                run_id = (query.get("run_id") or [""])[0]
                if not run_id:
                    return respond(400, _error("run_id is required; QA is cached per run"))
                try:
                    detail = state.browser.run_detail(run_id)
                except (FileNotFoundError, ValueError) as exc:
                    return respond(404, _error(f"run not found: {exc}", 404))
                for record in detail["annotations"]:
                    if record["video_id"] == video_id:
                        qa = state.qa.get(run_id, record)
                        if qa is None:
                            return respond(404, _error("QA not generated yet for this run", 404))
                        return respond(200, qa)
                return respond(
                    404, _error(f"video {video_id!r} has no annotation in this run", 404)
                )

            return respond(404, _error("not found", 404))
        except FileNotFoundError as exc:
            return respond(404, _error(f"not found: {exc}", 404))
        except ValueError as exc:
            return respond(400, _error(str(exc)))
        except Exception as exc:  # last resort so the UI gets JSON instead of a traceback
            return respond(500, _error(f"{type(exc).__name__}: {exc}", 500))

    return app


def _qa_status(state: AppState, run_id: str) -> dict[str, Any]:
    """Return the latest QA job, review report and rejected counts for a run."""

    selection, report_path = state.jobs.latest_qa_report(run_id)
    report = _load_json(report_path) if report_path is not None else None
    jobs = [
        job
        for job in state.jobs.list_jobs()
        if job["run_id"] == run_id and job.get("operation") == "qa"
    ]
    latest = jobs[0] if jobs else None
    rejected_total = 0
    if report:
        for video in report.get("videos", []):
            rejected_total += int(video.get("rejected_total", 0))
    return {
        "job": latest,
        "report": report,
        "report_url": f"/api/runs/{run_id}/qa-report" if report else None,
        "report_kind": selection,
        "rejected_total": rejected_total,
    }


def _live_job_status(state: AppState) -> dict[str, str]:
    return {
        job["run_id"]: job["status"]
        for job in state.jobs.list_jobs()
        if job["status"] in {"queued", "running"}
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _default_config_document(config_path: str | Path | None = None) -> dict[str, Any]:
    """Return the effective default config: explicit file, package example, or skeleton."""

    if config_path:
        document = _load_json(Path(config_path).expanduser())
        if document is None:
            raise ValueError(f"default config could not be read: {config_path}")
        return document
    from importlib.resources import files

    try:
        resource = files("videocap").joinpath("default_config.json")
        if resource.is_file():
            return json.loads(resource.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        pass
    document = _load_json(Path(__file__).resolve().parents[1] / "configs" / "videocap.json")
    if document is not None:
        return document
    return {
        "pipeline": {
            "window_ms": 24000,
            "overlap_ms": 2000,
            "evidence_frames": 8,
            "output_name": "annotations.jsonl",
        },
        "vlm": {
            "base_url": "https://open.bigmodel.cn/api/paas/v4",
            "api_key_env": "ZHIPU_API_KEY",
            "model": "glm-4.6v-flash",
            "timeout_sec": 300,
        },
        "llm": {
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-flash",
            "timeout_sec": 300,
        },
    }


def _serve_static(start_response: Callable[..., Any], name: str) -> list[bytes]:
    path = STATIC_DIR / name
    if not path.is_file():
        return _json_response(start_response, 404, _error("static file not found", 404))
    body = path.read_bytes()
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix == ".html":
        content_type = "text/html; charset=utf-8"
    elif path.suffix in {".js", ".css"}:
        content_type += "; charset=utf-8"
    start_response(
        "200 OK",
        [
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-cache"),
        ],
    )
    return [body]


def _serve_file(
    environ: Mapping[str, Any], start_response: Callable[..., Any], path: Path, *, head_only: bool
) -> list[bytes]:
    size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    range_header = environ.get("HTTP_RANGE")
    start, end = 0, size - 1
    status = "200 OK"
    if range_header:
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
        if match:
            start_text, end_text = match.groups()
            if start_text:
                start = int(start_text)
                end = min(int(end_text), size - 1) if end_text else size - 1
            elif end_text:
                start = max(0, size - int(end_text))
            if start > end or start >= size:
                start_response("416 Range Not Satisfiable", [("Content-Range", f"bytes */{size}")])
                return [b""]
            status = "206 Partial Content"
    length = end - start + 1
    headers = [
        ("Content-Type", content_type),
        ("Accept-Ranges", "bytes"),
        ("Content-Length", str(length)),
        ("Content-Range", f"bytes {start}-{end}/{size}"),
    ]
    if head_only or environ.get("REQUEST_METHOD") == "HEAD":
        start_response(status, headers)
        return [b""]
    with path.open("rb") as handle:
        handle.seek(start)
        body = handle.read(length)
    start_response(status, headers)
    return [body]


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_root: str | Path = "runs",
    qa_root: str | Path | None = None,
    config_path: str | Path | None = None,
    access_token: str | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> ThreadingHTTPServer:
    state = AppState(runs_root, qa_root, config_path=config_path)
    if host not in _LOCAL_HOSTS and not access_token and not state.access_token:
        raise ValueError(
            "non-loopback bind requires an access token (use --token or VIDEOCAP_UI_TOKEN)"
        )
    if access_token is not None:
        state.access_token = access_token
    if allowed_hosts:
        state.allowed_hosts = {host.strip().lower() for host in allowed_hosts if host.strip()}
    app = _make_wsgi(state)
    server = ThreadingHTTPServer((host, port), partial(_Handler, app))  # type: ignore[arg-type]
    server.state = state  # type: ignore[attr-defined]
    return server


class _Handler(BaseHTTPRequestHandler):
    server_version = "VideoCapUI/0.2"

    def __init__(self, app: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self.app = app
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        if urlparse(self.path).path == "/api/events":
            self._serve_events()
            return
        self._dispatch()

    def _serve_events(self) -> None:
        state: AppState = self.server.state  # type: ignore[attr-defined]
        parsed = urlparse(self.path)
        environ = {
            "REQUEST_METHOD": "GET",
            "HTTP_HOST": self.headers.get("Host", ""),
            "HTTP_ORIGIN": self.headers.get("Origin", ""),
            "HTTP_AUTHORIZATION": self.headers.get("Authorization", ""),
            "HTTP_X_VIDEOCAP_TOKEN": self.headers.get("X-VideoCap-Token", ""),
        }
        rejection = _security_check(state, environ, parsed.path, parse_qs(parsed.query))
        if rejection is not None:
            body = json.dumps(_error(rejection[1], rejection[0])).encode("utf-8")
            self.send_response(rejection[0])
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last = None
        last_send = time.monotonic()
        deadline = last_send + 300
        try:
            while time.monotonic() < deadline:
                snapshot = _runs_snapshot(state)
                payload = json.dumps(
                    {**snapshot, "job_status": _live_job_status(state)}, sort_keys=True
                )
                now = time.monotonic()
                if payload != last or now - last_send >= 15:
                    # A periodic comment also reveals dead browser connections promptly.
                    self.wfile.write(
                        f"event: update\ndata: {payload}\n\n".encode()
                        if payload != last
                        else b": keep-alive\n\n"
                    )
                    self.wfile.flush()
                    last = payload
                    last_send = now
                state.wait_changed(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch()

    def _dispatch(self) -> None:
        environ = {
            "REQUEST_METHOD": self.command,
            "PATH_INFO": urlparse(self.path).path,
            "QUERY_STRING": urlparse(self.path).query,
            "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
            "CONTENT_TYPE": self.headers.get("Content-Type", ""),
            "HTTP_RANGE": self.headers.get("Range"),
            "wsgi.input": self.rfile,
            "SERVER_NAME": self.server.server_address[0],
            "SERVER_PORT": str(self.server.server_address[1]),
            "HTTP_HOST": self.headers.get("Host", ""),
            "HTTP_ORIGIN": self.headers.get("Origin", ""),
            "HTTP_AUTHORIZATION": self.headers.get("Authorization", ""),
            "HTTP_X_VIDEOCAP_TOKEN": self.headers.get("X-VideoCap-Token", ""),
        }

        def start_response(status: str, headers: list[tuple[str, str]]) -> None:
            code = int(status.split()[0])
            self.send_response(code)
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()

        body = self.app(environ, start_response)
        if self.command != "HEAD":
            streaming = self.path.startswith("/api/events")
            for chunk in body:
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                self.wfile.write(chunk)
                if streaming:
                    self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_root: str | Path = "runs",
    open_browser: bool = False,
    config_path: str | Path | None = None,
    access_token: str | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> None:
    server = make_server(
        host,
        port,
        runs_root=runs_root,
        config_path=config_path,
        access_token=access_token,
        allowed_hosts=allowed_hosts,
    )
    url_host = "127.0.0.1" if host in {"0.0.0.0", ""} else host
    url = f"http://{url_host}:{server.server_address[1]}"
    print(f"VideoCap UI running at {url} (press Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser

        threading.Thread(
            target=lambda: (time.sleep(0.4), webbrowser.open(url)), daemon=True
        ).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["AppState", "QAStore", "make_server", "serve"]
