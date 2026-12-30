"""HTTP transport for the VideoCap UI.

``make_router`` contains the pure WSGI request dispatcher; it has no background-job logic.
The handler/server and QARunStore live in :mod:`videocap.ui` and remain thin adapters.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse


def make_router(state, _json_response):
    def _error(message, status=400):
        return {"error": message, "status": status}

    def _read_body(environ):
        from videocap.ui import _read_body as impl

        return impl(environ)

    def _runs_snapshot(state):
        from videocap.ui import _runs_snapshot as impl

        return impl(state)

    def _qa_status(state, run_id):
        from videocap.ui import _qa_status as impl

        return impl(state, run_id)

    def _serve_static(start_response, name):
        from videocap.ui import _serve_static as impl

        return impl(start_response, name)

    def _serve_file(environ, start_response, path, **kw):
        from videocap.ui import _serve_file as impl

        return impl(environ, start_response, path, **kw)

    def _default_config_document(config_path=None):
        from videocap.ui import _default_config_document as impl

        return impl(config_path)

    from videocap.config import Config
    from videocap.jobs import RevisionConflict
    from videocap.ui import _load_json, _security_check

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
                factuality_config = body.get("factuality_config")
                if factuality_config is not None and not isinstance(factuality_config, dict):
                    return respond(400, _error("factuality_config must be an object"))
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
                        factuality_config=factuality_config,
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

    return app


__all__ = ["make_router"]
