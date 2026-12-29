import json
import threading
import urllib.request
from pathlib import Path

from videocap.ui import AppState, _make_wsgi


def _wsgi_call(app, method, path, body=None, headers=None):
    headers = headers or {}
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path.split("?", 1)[0],
        "QUERY_STRING": path.split("?", 1)[1] if "?" in path else "",
        "CONTENT_LENGTH": "0",
        "wsgi.input": __import__("io").BytesIO(),
        "HTTP_RANGE": headers.get("Range"),
        "HTTP_HOST": headers.get("Host", "127.0.0.1:8765"),
        "HTTP_ORIGIN": headers.get("Origin"),
        "HTTP_X_VIDEOCAP_TOKEN": headers.get("X-VideoCap-Token", ""),
        "HTTP_AUTHORIZATION": headers.get("Authorization", ""),
    }
    if headers.get("Host") is None:
        environ["HTTP_HOST"] = "127.0.0.1:8765"
    if body is not None:
        raw = json.dumps(body).encode()
        environ["CONTENT_LENGTH"] = str(len(raw))
        environ["wsgi.input"] = __import__("io").BytesIO(raw)
    captured = {}
    chunks = []

    def start_response(status, response_headers):
        captured["status"] = int(status.split()[0])
        captured["headers"] = dict(response_headers)

    chunks.extend(app(environ, start_response))
    return captured["status"], captured["headers"], b"".join(chunks)


def _record(video_id="demo", caption="A rabbit hops."):
    return {
        "schema_version": "videocap/v0.2",
        "video_id": video_id,
        "duration_ms": 1_000,
        "captions": {
            name: caption for name in ("short", "main_object", "background", "camera", "detailed")
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": 1_000,
                "evidence_frames_ms": [0, 999],
                "caption": caption,
            }
        ],
    }


def _make_run(root: Path, run_id="r1", *, annotations=None, failures=None, summary=None):
    run = root / run_id
    (run / "stages").mkdir(parents=True, exist_ok=True)
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": {"videos": 1, "sha256": "abc", "manifest": "v.jsonl"},
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
    )
    (run / "config.json").write_text(json.dumps({"vlm": {"model": "v"}, "llm": {"model": "l"}}))
    annotations = [_record()] if annotations is None else annotations
    (run / "annotations.jsonl").write_text("".join(json.dumps(a) + "\n" for a in annotations))
    (run / "failures.jsonl").write_text("".join(json.dumps(f) + "\n" for f in (failures or [])))
    if summary is not None:
        (run / "summary.json").write_text(json.dumps(summary))
    return run


def test_static_files_and_default_config_are_served(tmp_path, monkeypatch):
    app = _make_wsgi(AppState(tmp_path / "runs"))
    status, headers, body = _wsgi_call(app, "GET", "/")
    assert status == 200 and b"VideoCap" in body and "text/html" in headers["Content-Type"]
    status, _, body = _wsgi_call(app, "GET", "/static/app.js")
    assert status == 200 and b"selectRun" in body
    status, _, body = _wsgi_call(app, "GET", "/static/..%2Fsecrets")
    assert status == 400
    status, _, body = _wsgi_call(app, "GET", "/api/config/defaults")
    config = json.loads(body)
    assert "vlm" in config and "llm" in config and "pipeline" in config

    # Developer convenience endpoint: build manifest JSONL from explicit local files.
    video = tmp_path / "My Clip!.mp4"
    video.write_bytes(b"video")
    import scripts.create_manifest as create_manifest

    monkeypatch.setattr(create_manifest, "video_duration_ms", lambda path: 1000)
    status, _, body = _wsgi_call(
        app,
        "POST",
        "/api/manifest",
        {"videos": [str(video)], "split": "test"},
    )
    assert status == 200
    payload = json.loads(body)
    record = payload["manifest"].strip()
    assert json.loads(record) == {
        "video_id": "My_Clip",
        "video_path": str(video),
        "duration_ms": 1000,
        "metadata": {"split": "test"},
    }
    status, _, body = _wsgi_call(
        app, "POST", "/api/manifest", {"videos": [str(tmp_path / "missing.mp4")]}
    )
    assert status == 400 and "does not exist" in json.loads(body)["error"]


def test_runs_listing_and_detail_include_media_urls(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake video bytes")
    root = tmp_path / "runs"
    run = _make_run(
        root,
        "r1",
        summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0, "duration_sec": 1.5},
    )
    (run / "input_manifest.jsonl").write_text(
        json.dumps({"video_id": "demo", "video_path": str(video), "duration_ms": 1000}) + "\n"
    )
    app = _make_wsgi(AppState(root))

    status, _, body = _wsgi_call(app, "GET", "/api/runs")
    runs = json.loads(body)["runs"]
    assert runs[0]["run_id"] == "r1" and runs[0]["status"] == "completed"
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1")
    detail = json.loads(body)
    assert detail["annotations"][0]["video_id"] == "demo"
    assert detail["media"]["demo"] == "/api/runs/r1/media/demo"

    status, headers, body = _wsgi_call(app, "GET", "/api/runs/r1/media/demo")
    assert status == 200 and body == b"fake video bytes" and headers["Accept-Ranges"] == "bytes"
    status, headers, body = _wsgi_call(
        app, "GET", "/api/runs/r1/media/demo", headers={"Range": "bytes=0-3"}
    )
    assert status == 206 and body == b"fake" and headers["Content-Range"].startswith("bytes 0-3/")
    status, _, _ = _wsgi_call(app, "GET", "/api/runs/..%2Fetc")
    assert status == 400


def test_manifest_validation_reports_errors_before_starting_a_job(tmp_path):
    state = AppState(tmp_path / "runs")
    app = _make_wsgi(state)
    base = {
        "config": {
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        }
    }
    for manifest, fragment in [
        ("", "manifest JSONL is required"),
        ("{not json}", "invalid manifest JSON"),
        (json.dumps({"video_id": "x"}), "duration_ms"),
        (
            json.dumps(
                {"video_id": "x", "video_path": str(tmp_path / "missing.mp4"), "duration_ms": 1000}
            ),
            "video does not exist",
        ),
    ]:
        status, _, body = _wsgi_call(app, "POST", "/api/jobs", {"manifest": manifest, **base})
        assert status == 400 and fragment in json.loads(body)["error"], json.loads(body)


def test_job_runs_in_background_and_run_becomes_visible(tmp_path, monkeypatch):
    from videocap import api

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    manifest = json.dumps({"video_id": "demo", "video_path": "clip.mp4", "duration_ms": 1000})
    root = tmp_path / "runs"
    state = AppState(root)
    job_id_holder = {}

    def fake_run_pipeline(
        manifest_path,
        config,
        output_root,
        run_id,
        split,
        verify_durations,
        resume=False,
        should_stop=None,
    ):
        from videocap.api import RunHandle

        run_dir = Path(output_root) / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text(
            json.dumps({"dataset": {"videos": 1, "sha256": "x"}})
        )
        (run_dir / "config.json").write_text(json.dumps(config.to_dict()))
        (run_dir / "annotations.jsonl").write_text(json.dumps(_record()) + "\n")
        (run_dir / "failures.jsonl").write_text("")
        (run_dir / "summary.json").write_text(
            json.dumps(
                {"run_id": run_id, "videos": 1, "succeeded": 1, "failed": 0, "duration_sec": 0.1}
            )
        )
        return RunHandle(run_dir, {"run_id": run_id, "videos": 1, "succeeded": 1, "failed": 0})

    monkeypatch.setattr(api, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("videocap.jobs.check_video_duration", lambda path, duration_ms: duration_ms)
    started = state.jobs.create(
        manifest_bytes=manifest.encode(),
        config_document={
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        },
        run_id="ui-run",
        base_dir=tmp_path,
    )
    job_id_holder["started"] = started
    final = state.jobs.wait(started["job_id"], timeout=5)
    assert final["status"] == "done", final
    assert (root / "ui-run" / "ui_job.json").is_file()
    app = _make_wsgi(state)
    status, _, body = _wsgi_call(app, "GET", "/api/runs")
    runs = json.loads(body)["runs"]
    assert runs[0]["run_id"] == "ui-run" and runs[0]["succeeded"] == 1
    status, _, body = _wsgi_call(app, "GET", "/api/runs/ui-run")
    assert json.loads(body)["media"]["demo"] == "/api/runs/ui-run/media/demo"


def test_failed_job_surfaces_error_status(tmp_path, monkeypatch):
    from videocap import api

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    manifest = json.dumps({"video_id": "demo", "video_path": "clip.mp4", "duration_ms": 1000})
    monkeypatch.setattr("videocap.jobs.check_video_duration", lambda path, duration_ms: duration_ms)
    monkeypatch.setattr(
        api, "run_pipeline", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("missing API key"))
    )
    state = AppState(tmp_path / "runs")
    started = state.jobs.create(
        manifest_bytes=manifest.encode(),
        config_document={
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        },
        run_id="bad-run",
        base_dir=tmp_path,
    )
    final = state.jobs.wait(started["job_id"], timeout=5)
    assert final["status"] == "failed" and "missing API key" in final["error"]


def test_qa_endpoint_builds_and_caches_template_questions(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    app = _make_wsgi(AppState(root))
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1")
    assert json.loads(body)["qa_ready"] == []  # nothing cached yet

    status, _, body = _wsgi_call(app, "POST", "/api/runs/r1/qa")
    assert status == 200
    qa = json.loads(body)["qa"]
    assert qa[0]["video_id"] == "demo"
    # single-event videos have no alternative boundary, so no choice item exists
    assert qa[0]["examples"]
    assert all(item["task"] != "temporal_grounding_choice" for item in qa[0]["examples"])
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1")
    assert json.loads(body)["qa_ready"] == ["demo"]
    status, _, body = _wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=r1")
    assert status == 200 and json.loads(body)["examples"]
    status, _, body = _wsgi_call(app, "POST", "/api/runs/r1/qa")
    assert len(json.loads(body)["qa"]) == 1  # only records present in the run


def test_qa_ready_skips_video_ids_that_cannot_map_to_a_cache_file(tmp_path):
    root = tmp_path / "runs"
    _make_run(
        root,
        "r1",
        annotations=[_record("we/ird")],
        summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0},
    )
    app = _make_wsgi(AppState(root))
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1")
    assert json.loads(body)["qa_ready"] == []
    assert _wsgi_call(app, "POST", "/api/runs/r1/qa")[0] == 400


def test_export_json_and_csv(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    app = _make_wsgi(AppState(root))
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1/export?format=json")
    assert status == 200 and json.loads(body)["annotations"][0]["video_id"] == "demo"
    status, headers, body = _wsgi_call(app, "GET", "/api/runs/r1/export?format=csv")
    assert status == 200 and "text/csv" in headers["Content-Type"]
    assert b"video_id,schema_version,duration_ms" in body and b"demo" in body
    status, headers, body = _wsgi_call(app, "GET", "/api/runs/r1/export?format=xml")
    assert status == 400 and "unsupported export format" in json.loads(body)["error"]


def test_real_http_server_serves_index_and_api(tmp_path):
    from videocap.ui import make_server

    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    server = make_server("127.0.0.1", 0, runs_root=root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert "VideoCap" in html
        runs = json.loads(urllib.request.urlopen(base + "/api/runs", timeout=5).read())
        assert runs["runs"][0]["run_id"] == "r1"
    finally:
        server.shutdown()
        server.server_close()
