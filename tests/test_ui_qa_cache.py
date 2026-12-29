import json
import threading

import pytest
from test_ui import _make_run, _record, _wsgi_call

from videocap import api
from videocap.jobs import JobManager
from videocap.ui import AppState, QAStore, _make_wsgi


def _record_with_caption(video_id, caption):
    record = _record(video_id, caption)
    return record


def test_qa_cache_is_scoped_per_run_and_invalidated_when_annotation_changes(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "run-a", annotations=[_record("demo", "A rabbit wakes.")])
    _make_run(root, "run-b", annotations=[_record("demo", "A butterfly flies.")])
    app = _make_wsgi(AppState(root))

    # Build QA for run-a, then read it back with an explicit run_id.
    status, _, body = _wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=run-a")
    assert status == 404  # not built yet
    status, _, body = _wsgi_call(app, "POST", "/api/runs/run-a/qa")
    assert status == 200
    qa_a = json.loads(body)["qa"][0]
    assert "A rabbit wakes." in json.dumps(qa_a)

    # Same video_id in run-b must NOT be served run-a's cache; it builds its own.
    detail = json.loads(_wsgi_call(app, "GET", "/api/runs/run-b")[2])
    assert detail["qa_ready"] == []
    status, _, body = _wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=run-b")
    assert status == 404
    status, _, body = _wsgi_call(app, "POST", "/api/runs/run-b/qa")
    qa_b = json.loads(body)["qa"][0]
    assert qa_b["source_sha256"] != qa_a["source_sha256"]
    assert "A butterfly flies." in json.dumps(qa_b)

    # A fresh GET returns each run's own record.
    got_a = json.loads(_wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=run-a")[2])
    got_b = json.loads(_wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=run-b")[2])
    assert got_a["video_id"] == got_b["video_id"] == "demo"
    assert "A rabbit wakes." in json.dumps(got_a)
    assert "A butterfly flies." in json.dumps(got_b)


def test_qa_cache_is_rebuilt_after_the_annotation_record_changes(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "A rabbit wakes.")])
    state = AppState(root)
    app = _make_wsgi(state)
    _wsgi_call(app, "POST", "/api/runs/r1/qa")
    assert "A rabbit wakes." in json.dumps(
        json.loads(_wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=r1")[2])
    )

    # Re-annotate the same video in place: the cached QA is stale now.
    _make_run(
        root, "r1", annotations=[_record("demo", "A butterfly flies.")], summary={"videos": 1}
    )
    assert json.loads(_wsgi_call(app, "GET", "/api/runs/r1")[2])["qa_ready"] == []
    assert _wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=r1")[0] == 404
    _wsgi_call(app, "POST", "/api/runs/r1/qa")
    assert "A butterfly flies." in json.dumps(
        json.loads(_wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=r1")[2])
    )


def test_qa_get_requires_run_id_and_reports_scope_errors(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo")])
    app = _make_wsgi(AppState(root))
    status, _, body = _wsgi_call(app, "GET", "/api/videos/demo/qa")
    assert status == 400 and "run_id" in json.loads(body)["error"]
    status, _, body = _wsgi_call(app, "GET", "/api/videos/demo/qa?run_id=missing")
    assert status == 404
    status, _, body = _wsgi_call(app, "POST", "/api/runs/r1/qa")
    status, _, body = _wsgi_call(app, "GET", "/api/videos/not-in-run/qa?run_id=r1")
    assert status == 404 and "no annotation" in json.loads(body)["error"]


def test_qa_store_builds_once_and_tolerates_corrupt_cache_files(tmp_path):
    store = QAStore(tmp_path / "qa")
    record = _record("demo", "A rabbit wakes.")
    first = store.build("r1", record)
    path = store.path("r1", "demo")
    assert path.is_file()
    path.write_text("{corrupt", encoding="utf-8")
    rebuilt = store.build("r1", record)
    assert rebuilt["examples"] == first["examples"]
    assert store.ready("r1", record) is True


def test_resuming_a_run_that_is_already_running_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("videocap.jobs.check_video_duration", lambda path, duration_ms: duration_ms)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    gate = threading.Event()
    calls = []

    def slow_pipeline(
        manifest_path,
        config,
        output_root,
        run_id,
        split,
        verify_durations,
        resume=False,
        should_stop=None,
    ):
        calls.append(resume)
        run_dir = __import__("pathlib").Path(output_root) / run_id
        run_dir.mkdir(parents=True)
        gate.wait(3)
        from videocap.api import RunHandle

        return RunHandle(run_dir, {"run_id": run_id, "videos": 1, "succeeded": 1, "failed": 0})

    monkeypatch.setattr(api, "run_pipeline", slow_pipeline)
    manager = JobManager(tmp_path / "runs")
    manifest = json.dumps(
        {"video_id": "demo", "video_path": str(video), "duration_ms": 1000}
    ).encode()
    config = {
        "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
        "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
    }
    job = manager.create(manifest_bytes=manifest, config_document=config, run_id="demo-run")
    # A second start for the same run is rejected while the first is still queued/running.
    with pytest.raises(ValueError, match="already has a job in progress"):
        manager.create(
            manifest_bytes=manifest, config_document=config, run_id="demo-run", resume=True
        )
    gate.set()
    assert manager.wait(job["job_id"], timeout=3)["status"] == "done"
    assert calls == [False]


def test_qa_generation_job_runs_in_background_and_records_report(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "The rabbit wakes up, then walks outside.")])
    state = AppState(root)

    import videocap.api as api_module

    def fake_generate_qa(
        annotations,
        *,
        output,
        config=None,
        report=None,
        split="unspecified",
        include_choices=True,
        generated_questions=4,
        output_root="qa_runs",
        run_id=None,
        resume=False,
        review_config=None,
        max_batch_failures=None,
        should_stop=None,
    ):
        from videocap.qa_runner import QARunResult

        qa_dir = __import__("pathlib").Path(output_root) / (run_id or "x")
        qa_dir.mkdir(parents=True, exist_ok=True)
        report_path = None
        if report is not None:
            report_path = __import__("pathlib").Path(report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(
                    {
                        "schema_version": "videocap-qa-report/v0.1",
                        "videos": [
                            {
                                "video_id": "demo",
                                "rejected_total": 2,
                                "rejected_by_reason": {"weak_grounding": 2},
                            }
                        ],
                        "review_summary": {
                            "by_video": {
                                "demo": {"supported": 1, "unsupported": 0, "uncertain": 0}
                            },
                            "by_model": {
                                "reviewer": {"supported": 1, "unsupported": 0, "uncertain": 0}
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
        out = __import__("pathlib").Path(output)
        out.write_text('{"video_id":"demo"}', encoding="utf-8")
        return QARunResult(qa_dir, out, report_path, {"videos": 1, "succeeded": 1, "failed": 0})

    monkeypatch.setattr(api_module, "generate_qa", fake_generate_qa)
    started = state.jobs.start_qa(
        run_id="r1",
        qa_root=state.qa_root,
        config_document={
            "vlm": {"base_url": "https://v/e/v1", "api_key_env": "K", "model": "v"},
            "llm": {"base_url": "https://l/v1", "api_key_env": "K", "model": "l"},
        },
        generated_questions=2,
        review_config={
            "vlm": {"base_url": "https://v/e/v1", "api_key_env": "K", "model": "v"},
            "llm": {"base_url": "https://l/v1", "api_key_env": "K", "model": "reviewer"},
        },
    )
    final = state.jobs.wait(started["job_id"], timeout=3)
    assert final["status"] == "done", final
    assert final["operation"] == "qa"
    app = _make_wsgi(state)
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1/qa-status")
    qa_status = json.loads(body)
    assert qa_status["report"]["review_summary"]["by_video"]["demo"]["supported"] == 1
    assert qa_status["rejected_total"] == 2
    status, _, body = _wsgi_call(app, "GET", "/api/runs/r1/qa-report")
    assert status == 200 and json.loads(body)["videos"][0]["rejected_total"] == 2


def test_sse_server_emits_initial_snapshot_and_updates_on_change(tmp_path):
    import socket
    import threading

    from videocap.ui import make_server

    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    server = make_server("127.0.0.1", 0, runs_root=root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        sock.sendall(b"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        first = sock.recv(4096)
        assert b"200 OK" in first
        while b"event: update" not in first:
            first += sock.recv(4096)
        assert b"r1" in first
        _make_run(
            root,
            "r2",
            annotations=[_record("b")],
            summary={"run_id": "r2", "videos": 1, "succeeded": 1, "failed": 0},
        )
        server.state.notify()
        sock.settimeout(3)
        second = sock.recv(65536)
        while b"r2" not in second:
            second += sock.recv(65536)
        assert b"r2" in second
        sock.close()
    finally:
        server.shutdown()
        server.server_close()


def test_qa_job_endpoint_validates_payload_and_reports_live_status(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo")])
    state = AppState(root)
    app = _make_wsgi(state)
    body = {
        "generated_questions": 2,
        "config": {
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        },
        "review_config": {
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {
                "base_url": "https://l.example/v1",
                "api_key_env": "L_KEY",
                "model": "reviewer",
            },
        },
    }
    captured = {}

    def fake_start_qa(**kwargs):
        captured.update(kwargs)
        return {
            "job_id": "j1",
            "run_id": "r1",
            "operation": "qa",
            "status": "queued",
            "progress": {"stage": "queued"},
        }

    monkeypatch.setattr(state.jobs, "start_qa", fake_start_qa)
    status, _, raw = _wsgi_call(app, "POST", "/api/runs/r1/qa-job", body)
    assert status == 202 and json.loads(raw)["job_id"] == "j1"
    assert captured["run_id"] == "r1" and captured["generated_questions"] == 2
    assert captured["review_config"]["llm"]["model"] == "reviewer"
    assert captured["config_document"]["llm"]["model"] == "l"

    for bad in (
        {"generated_questions": 0},
        {"generated_questions": "x"},
        {"review_config": "not-a-dict"},
    ):
        status, _, raw = _wsgi_call(app, "POST", "/api/runs/r1/qa-job", bad)
        assert status == 400, (bad, raw)
    status, _, raw = _wsgi_call(app, "POST", "/api/runs/missing/qa-job", body)
    assert status == 404
