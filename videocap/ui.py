"""Local-first web interface for VideoCap.

A dependency-free WSGI application: the browser lists and starts annotation runs,
watches progress, browses annotations on a timeline, plays the source video and
generates QA. Jobs run in a background thread backed by the same run directories
and Python API as the CLI.
"""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from videocap.io import atomic_write_json
from videocap.jobs import JobManager, RunBrowser
from videocap.qa import build_qa_record

STATIC_DIR = Path(__file__).parent / "ui_static"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_QA_REQUIRED_KEYS = ("task", "question", "answer", "provenance")


class AppState:
    def __init__(self, runs_root: str | Path = "runs", qa_root: str | Path | None = None) -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.qa_root = Path(qa_root).expanduser().resolve() if qa_root else self.runs_root / "_qa"
        self.jobs = JobManager(self.runs_root)
        self.browser = RunBrowser(self.runs_root)
        self.qa_dir = self.qa_root
        self.qa_dir.mkdir(parents=True, exist_ok=True)
        self._qa_lock = threading.Lock()


def _json_response(start_response, status: int, payload: Any) -> list[bytes]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    start_response(
        f"{status} {HTTPStatus(status).phrase}",
        [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body)))],
    )
    return [body]


def _error(message: str, status: int = 400) -> dict[str, Any]:
    return {"error": message, "status": status}


def _qa_path(state: AppState, video_id: str) -> Path:
    if not _SAFE_ID.match(video_id):
        raise ValueError("invalid video id")
    return state.qa_dir / f"{video_id}.json"


def _existing_qa(state: AppState, video_id: str) -> dict[str, Any] | None:
    path = _qa_path(state, video_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _make_wsgi(state: AppState) -> Callable[..., Any]:
    def app(environ: Mapping[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = urlparse(environ.get("PATH_INFO", "/")).path
        query = parse_qs(environ.get("QUERY_STRING", ""))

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
                return respond(200, _default_config_document())

            if method == "POST" and path == "/api/manifest":
                length = int(environ.get("CONTENT_LENGTH") or 0)
                try:
                    body = json.loads(environ["wsgi.input"].read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    return respond(400, _error(f"invalid JSON body: {exc}"))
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

            if method == "POST" and path == "/api/config/validate":
                length = int(environ.get("CONTENT_LENGTH") or 0)
                try:
                    document = json.loads(environ["wsgi.input"].read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    return respond(400, _error(f"invalid JSON body: {exc}"))
                try:
                    from videocap.config import Config

                    resolved = Config.from_dict(document).to_dict()
                except Exception as exc:
                    return respond(400, _error(f"{type(exc).__name__}: {exc}"))
                return respond(200, {"config": resolved})

            if method == "GET" and path == "/api/runs":
                jobs = {job["run_id"]: job for job in state.jobs.list_jobs()}
                runs = state.browser.list_runs()
                for run in runs:
                    job = jobs.get(run["run_id"])
                    if job:
                        run["job"] = job
                return respond(200, {"runs": runs})

            match = re.fullmatch(r"/api/runs/([^/]+)", path)
            if match and method == "GET":
                detail = state.browser.run_detail(match.group(1))
                detail["media"] = {
                    video_id: f"/api/runs/{quote(match.group(1))}/media/{quote(video_id)}"
                    for video_id in state.browser.media_index(match.group(1))
                }
                detail["qa_ready"] = state.browser.qa_ready(match.group(1), state.qa_dir)
                return respond(200, detail)

            match = re.fullmatch(r"/api/runs/([^/]+)/media/([^/]+)", path)
            if match and method in {"GET", "HEAD"}:
                video_path = state.browser.video_file(match.group(1), match.group(2))
                return _serve_file(environ, start_response, video_path, head_only=method == "HEAD")

            match = re.fullmatch(r"/api/runs/([^/]+)/export", path)
            if match and method == "GET":
                run_id = match.group(1)
                state.browser.run_detail(run_id)  # validates the run id
                fmt = (query.get("format") or ["json"])[0]
                primary, annotations, failures = state.browser.export(run_id)
                if fmt == "csv":
                    import csv
                    import io

                    fields = [
                        "video_id",
                        "schema_version",
                        "duration_ms",
                        "split",
                        "captions",
                        "events",
                    ]
                    buffer = io.StringIO()
                    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                    for record in annotations:
                        row = {
                            "video_id": record.get("video_id", ""),
                            "schema_version": record.get("schema_version", ""),
                            "duration_ms": record.get("duration_ms", ""),
                            "split": record.get("split", ""),
                            "captions": json.dumps(record.get("captions", {}), ensure_ascii=False),
                            "events": json.dumps(record.get("events", []), ensure_ascii=False),
                        }
                        writer.writerow(row)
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
                return respond(200, {"annotations": annotations, "failures": failures})

            if method == "POST" and path == "/api/jobs":
                length = int(environ.get("CONTENT_LENGTH") or 0)
                try:
                    body = json.loads(environ["wsgi.input"].read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    return respond(400, _error(f"invalid JSON body: {exc}"))
                if not isinstance(body, dict):
                    return respond(400, _error("JSON body must be an object"))
                manifest_text = body.get("manifest")
                if not isinstance(manifest_text, str) or not manifest_text.strip():
                    return respond(400, _error("manifest JSONL is required"))
                config_document = body.get("config")
                if config_document is None:
                    config_document = _default_config_document()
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
                return respond(202, started)

            match = re.fullmatch(r"/api/jobs/([^/]+)", path)
            if match:
                try:
                    job = state.jobs.get(match.group(1))
                except KeyError:
                    return respond(404, _error("job not found", 404))
                return respond(200, job)

            if method == "POST" and path == "/api/jobs/resume":
                length = int(environ.get("CONTENT_LENGTH") or 0)
                try:
                    body = json.loads(environ["wsgi.input"].read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    return respond(400, _error(f"invalid JSON body: {exc}"))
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
                    )
                except ValueError as exc:
                    return respond(400, _error(str(exc)))
                return respond(202, job)

            match = re.fullmatch(r"/api/runs/([^/]+)/qa", path)
            if match and method == "POST":
                detail = state.browser.run_detail(match.group(1))
                results = []
                for record in detail["annotations"]:
                    qa = _existing_qa(state, record["video_id"])
                    if qa is None:
                        qa = build_qa_record(record)
                        with state._qa_lock:
                            atomic_write_json(_qa_path(state, record["video_id"]), qa)
                    results.append(qa)
                return respond(200, {"qa": results})

            match = re.fullmatch(r"/api/videos/([^/]+)/qa", path)
            if match and method == "GET":
                from urllib.parse import unquote

                qa = _existing_qa(state, unquote(match.group(1)))
                if qa is None:
                    return respond(404, _error("QA not generated yet", 404))
                return respond(200, qa)

            return respond(404, _error("not found", 404))
        except FileNotFoundError as exc:
            return respond(404, _error(f"not found: {exc}", 404))
        except ValueError as exc:
            return respond(400, _error(str(exc)))
        except Exception as exc:  # last resort so the UI gets JSON instead of a traceback
            return respond(500, _error(f"{type(exc).__name__}: {exc}", 500))

    return app


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _default_config_document() -> dict[str, Any]:
    """The example config bundled with the repository, if present, else a minimal skeleton."""

    for candidate in (Path.cwd() / "configs" / "videocap.json",):
        document = _load_json(candidate)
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
            "base_url": "https://api.siliconflow.cn/v1",
            "api_key_env": "SILICONFLOW_API_KEY",
            "model": "Qwen/Qwen3-VL-32B-Instruct",
            "frame_height": 460,
            "timeout_sec": 300,
            "max_retries": 2,
            "max_parse_retries": 2,
        },
        "llm": {
            "base_url": "https://vyceai.com/v1",
            "api_key_env": "VYCE_API_KEY",
            "model": "gpt-5.6-luna",
            "timeout_sec": 300,
            "max_retries": 2,
            "max_parse_retries": 2,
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
    body = path.read_bytes()[start : end + 1]
    start_response(status, headers)
    return [body]


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_root: str | Path = "runs",
    qa_root: str | Path | None = None,
) -> ThreadingHTTPServer:
    state = AppState(runs_root, qa_root)
    app = _make_wsgi(state)
    server = ThreadingHTTPServer((host, port), partial(_Handler, app))  # type: ignore[arg-type]
    server.state = state  # type: ignore[attr-defined]
    return server


class _Handler(BaseHTTPRequestHandler):
    server_version = "VideoCapUI/0.1"

    def __init__(self, app: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self.app = app
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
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
        }

        def start_response(status: str, headers: list[tuple[str, str]]) -> None:
            code = int(status.split()[0])
            self.send_response(code)
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()

        body = self.app(environ, start_response)
        if self.command != "HEAD":
            for chunk in body:
                self.wfile.write(chunk)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_root: str | Path = "runs",
    open_browser: bool = False,
) -> None:
    server = make_server(host, port, runs_root=runs_root)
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


__all__ = ["AppState", "make_server", "serve"]
