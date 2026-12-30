import io
import json
import threading
import time
from pathlib import Path

import pytest
from test_ui import _make_run, _record, _wsgi_call

from videocap.ui import AppState, _default_config_document, _make_wsgi


def _config():
    return {
        "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
        "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
    }


def test_default_config_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    package_default = _default_config_document()
    assert "vlm" in package_default and "llm" in package_default
    explicit = tmp_path / "custom.json"
    explicit.write_text(
        json.dumps(
            {
                "pipeline": {},
                "vlm": {"base_url": "https://custom/v1", "api_key_env": "K", "model": "custom"},
                "llm": {"base_url": "https://custom/v1", "api_key_env": "K", "model": "custom-l"},
            }
        )
    )
    assert _default_config_document(explicit)["vlm"]["model"] == "custom"
    root = tmp_path / "runs"
    app = _make_wsgi(AppState(root, config_path=explicit))
    defaults = json.loads(_wsgi_call(app, "GET", "/api/config/defaults")[2])
    assert defaults["vlm"]["model"] == "custom"
    source = json.loads(_wsgi_call(app, "GET", "/api/config/source")[2])
    assert "custom.json" in source["source"]


def test_started_job_progress_reports_stage_and_stop_flag(tmp_path):
    stop = threading.Event()

    class SlowPipeline:
        version = "test"
        progress_hook = None

        def __init__(self, *args):
            pass

        def process(self, sample, output_dir):
            output_dir.mkdir(parents=True)
            if self.progress_hook:
                self.progress_hook(
                    "boundary_review", {"video_id": sample.video_id, "done": 1, "total": 4}
                )
            if sample.video_id == "b":
                raise ValueError("stop now")
            return _record(sample.video_id)

    from videocap.config import Config
    from videocap.runner import run
    from videocap.structured import VideoSample

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    manifest = tmp_path / "v.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"video_id": n, "video_path": "clip.mp4", "duration_ms": 1000}) + "\n"
            for n in ("a", "b", "c")
        )
    )

    samples = tuple(VideoSample(n, video, 1000) for n in ("a", "b", "c"))
    result = run(
        SlowPipeline(),
        samples,
        Config.from_dict(_config()),
        manifest,
        tmp_path / "runs",
        run_id="progress",
        should_stop=stop.set if False else stop.is_set,
    )
    progress = json.loads((result.run_dir / "progress.json").read_text())
    assert progress["phase"] == "done" and progress["succeeded"] == 2 and progress["failed"] == 1

    # should_stop stops before the next video and marks the summary interrupted.
    stopping_run = stop.is_set
    stop.set()
    result2 = run(
        SlowPipeline(),
        samples,
        Config.from_dict(_config()),
        manifest,
        tmp_path / "runs",
        run_id="stopped",
        should_stop=stopping_run,
    )
    assert result2.summary["succeeded"] == 0 and result2.summary["interrupted"] is True
    progress2 = json.loads((result2.run_dir / "progress.json").read_text())
    assert progress2["phase"] == "cancelled"


def test_cancel_endpoint_marks_running_job_and_stops_before_processing(tmp_path, monkeypatch):
    monkeypatch.setattr("videocap.jobs.check_video_duration", lambda path, d: d)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    root = tmp_path / "runs"
    started_evt = threading.Event()
    release = threading.Event()
    got_stop = {}

    class SlowApi:
        def run_pipeline(
            self,
            manifest_path,
            config,
            output_root,
            run_id,
            split,
            resume,
            verify_durations,
            should_stop=None,
        ):
            got_stop["callable"] = callable(should_stop)
            started_evt.set()
            while not release.is_set():
                if should_stop and should_stop():
                    from videocap.api import RunHandle

                    rd = Path(output_root) / run_id
                    rd.mkdir(parents=True)
                    (rd / "summary.json").write_text(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "videos": 1,
                                "succeeded": 0,
                                "failed": 0,
                                "interrupted": True,
                            }
                        )
                    )
                    (rd / "progress.json").write_text(
                        json.dumps({"phase": "cancelled", "stage": "done"})
                    )
                    return RunHandle(
                        rd,
                        {
                            "run_id": run_id,
                            "videos": 1,
                            "succeeded": 0,
                            "failed": 0,
                            "interrupted": True,
                        },
                    )
                time.sleep(0.02)
            raise AssertionError("not cancelled")

    state = AppState(root)
    state.jobs._api = SlowApi()
    app = _make_wsgi(state)
    job = state.jobs.create(
        manifest_bytes=json.dumps(
            {"video_id": "v", "video_path": "clip.mp4", "duration_ms": 1000}
        ).encode(),
        config_document=_config(),
        run_id="r-cancel",
        base_dir=tmp_path,
    )
    assert started_evt.wait(2)
    status, _, body = _wsgi_call(app, "POST", f"/api/jobs/{job['job_id']}/cancel")
    assert status == 200
    final = state.jobs.wait(job["job_id"], timeout=3)
    assert final["status"] == "cancelled", final.get("error") or final
    release.set()
    assert got_stop["callable"] is True
    # Cancelling a completed job just returns its state.
    status, _, body = _wsgi_call(app, "POST", f"/api/jobs/{job['job_id']}/cancel")
    assert status == 200 and json.loads(body)["status"] == "cancelled"
    status, _, _ = _wsgi_call(app, "POST", "/api/jobs/nope/cancel")
    assert status == 404


def test_qa_report_pointer_ignores_stale_review_after_unreviewed_job(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "A rabbit hops.")])
    state = AppState(root)
    reports = root / "r1" / "qa_reports"
    reports.mkdir()
    reviewed = {
        "schema_version": "videocap-qa-report/v0.1",
        "videos": [
            {
                "video_id": "demo",
                "rejected_total": 3,
                "review_summary": {
                    "by_model": {"m": {"supported": 0, "unsupported": 3, "uncertain": 0}}
                },
            }
        ],
        "review_summary": {
            "by_video": {"demo": {"supported": 0, "unsupported": 3, "uncertain": 0}},
            "by_model": {"m": {"supported": 0, "unsupported": 3, "uncertain": 0}},
        },
    }
    rfile = reports / "qa-report__abc__g4.json"
    rfile.write_text(json.dumps(reviewed))
    (reports / "latest.json").write_text(json.dumps({"report": str(rfile)}))
    app = _make_wsgi(state)
    # The reviewed report pointer is usable by the aggregate even before a newer
    # unreviewed job exists; test the newer-report behavior first.
    (reports / "latest.none.json").write_text(
        json.dumps({"review_requested": False, "created_at": "2026-12-29T02:00:00+00:00"})
    )
    (reports / "latest.json").write_text(
        json.dumps(
            {
                "report": str(rfile),
                "created_at": "2026-12-29T01:00:00+00:00",
                "review_requested": True,
            }
        )
    )
    status = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/qa-status")[2])
    assert (
        status["report_kind"] == "unreviewed"
        and status["report"] is None
        and status["rejected_total"] == 0
    )
    assert _wsgi_call(app, "GET", "/api/runs/r1/qa-report")[0] == 404
    # A newer reviewed report restores the reviewed view.
    (reports / "latest.json").write_text(
        json.dumps(
            {
                "report": str(rfile),
                "created_at": "2026-12-29T03:00:00+00:00",
                "review_requested": True,
            }
        )
    )
    status = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/qa-status")[2])
    assert status["report_kind"] == "reviewed" and status["rejected_total"] == 3
    assert _wsgi_call(app, "GET", "/api/runs/r1/qa-report")[0] == 200


def test_revision_endpoint_saves_lineage_and_effective_export(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original caption.")])
    app = _make_wsgi(AppState(root))
    raw_before = (root / "r1" / "annotations.jsonl").read_text()
    body = {
        "captions": {
            **{
                name: "Original caption."
                for name in ("short", "main_object", "background", "camera", "detailed")
            },
            "short": "Edited caption.",
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 100,
                "end_ms": 900,
                "evidence_frames_ms": [100, 899],
                "caption": "Edited event.",
            }
        ],
    }
    status, _, raw = _wsgi_call(app, "PUT", "/api/runs/r1/videos/demo/revisions", body)
    assert status == 200 and json.loads(raw) == {"video_id": "demo", "revision": 1}
    assert (root / "r1" / "annotations.jsonl").read_text() == raw_before
    status, _, raw = _wsgi_call(app, "GET", "/api/runs/r1")
    detail = json.loads(raw)
    assert detail["annotations"][0]["captions"]["short"] == "Edited caption."
    assert detail["annotations_original"][0]["captions"]["short"] == "Original caption."
    assert detail["revisions"]["demo"]["revision"] == 1
    export = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/export?format=json")[2])
    assert export["annotations"][0]["events"][0]["caption"] == "Edited event."
    # A second revision appends and increments.
    status, _, raw = _wsgi_call(
        app, "PUT", "/api/runs/r1/videos/demo/revisions", {"captions": body["captions"]}
    )
    assert status == 200 and json.loads(raw)["revision"] == 2
    # Invalid events are rejected.
    status, _, raw = _wsgi_call(app, "PUT", "/api/runs/r1/videos/demo/revisions", {"events": []})
    assert status == 400
    # Unknown video 404.
    status, _, _ = _wsgi_call(app, "PUT", "/api/runs/r1/videos/nope/revisions", body)
    assert status == 404


def test_qa_jobs_separate_reports_and_cancel_uses_stop_flag(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Rabbit hops.")])
    state = AppState(root)
    calls = []

    class FakeApi:
        def generate_qa(self, annotations, **kw):
            calls.append(kw)
            report = kw.get("report")
            if report is not None:
                report = Path(report)
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text(
                    json.dumps({"videos": [{"video_id": "demo", "rejected_total": 4}]})
                )
            out = Path(kw["output"])
            out.write_text("{}")
            from videocap.qa_runner import QARunResult

            return QARunResult(
                Path(kw["output_root"]) / "run",
                out,
                Path(report) if report else None,
                {"videos": 1, "succeeded": 1, "failed": 0},
            )

    state.jobs._api = FakeApi()
    cfg = _config()
    reviewed = state.jobs.start_qa(
        run_id="r1",
        qa_root=state.qa_root,
        config_document=cfg,
        generated_questions=2,
        review_config=cfg,
    )
    first = state.jobs.wait(reviewed["job_id"], timeout=3)
    assert first["status"] == "done"
    assert calls[0]["resume"] is False
    assert calls[0]["should_stop"] is not None
    assert calls[0]["report"] != calls[0]["output"]
    assert "qa_reports" in str(calls[0]["report"])
    app = _make_wsgi(state)
    status = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/qa-status")[2])
    assert status["report_kind"] == "reviewed" and status["rejected_total"] == 4
    # A newer unreviewed job keeps its own report slot and no longer exposes the reviewed report.
    time.sleep(0.02)
    plain = state.jobs.start_qa(
        run_id="r1",
        qa_root=state.qa_root,
        config_document=cfg,
        generated_questions=1,
        review_config=None,
    )
    assert state.jobs.wait(plain["job_id"], timeout=3)["status"] == "done"
    assert calls[1]["report"] is None
    status = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/qa-status")[2])
    assert (
        status["report_kind"] == "unreviewed"
        and status["report"] is None
        and status["report_url"] is None
    )
    assert _wsgi_call(app, "GET", "/api/runs/r1/qa-report")[0] == 404
    # Old reviewed report files are preserved for auditing.
    assert list((root / "r1" / "qa_reports").glob("qa-report__*.json"))


def test_revision_is_seen_by_qa_and_original_stays_untouched(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original caption.")])
    app = _make_wsgi(AppState(root))
    body = {
        "captions": {
            **{
                n: "Original caption."
                for n in ("short", "main_object", "background", "camera", "detailed")
            },
            "short": "Edited caption.",
        }
    }
    status, _, _ = _wsgi_call(app, "PUT", "/api/runs/r1/videos/demo/revisions", body)
    assert status == 200
    # Effective record drives deterministic QA, while the original file is unchanged.
    detail = json.loads(_wsgi_call(app, "GET", "/api/runs/r1")[2])
    assert detail["annotations_original"][0]["captions"]["short"] == "Original caption."
    assert detail["annotations"][0]["captions"]["short"] == "Edited caption."
    revisions = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/revisions")[2])
    assert revisions["revisions"]["demo"]["revision"] == 1


def test_pipeline_reports_real_stage_progress_into_runner_progress_json(tmp_path):
    from videocap.config import Config, PipelineConfig
    from videocap.pipeline import VideoCap
    from videocap.runner import run
    from videocap.structured import (
        DIMENSIONS,
        EventCaption,
        EventProposal,
        EventWindow,
        VideoSample,
        WindowCaption,
    )

    class VLM:
        def caption_window(self, sample, window):
            return WindowCaption(
                window.window_id, {d: "x" for d in DIMENSIONS}, window.evidence_frames_ms
            )

        def review_event_boundary(self, sample, proposal, windows):
            return EventWindow(
                proposal.event_id,
                proposal.start_ms,
                proposal.end_ms - 1,
                (proposal.start_ms, proposal.end_ms - 1),
            )

        def caption_event(self, sample, event):
            return EventCaption(event, "caption", event.evidence_frames_ms)

    class LLM:
        def propose_events(self, windows, captions):
            return (
                EventProposal("event_0000", (windows[0].window_id,), "short", 0, windows[0].end_ms),
            )

        def merge_global_caption(self, windows, captions, events):
            return {d: "x" for d in DIMENSIONS}

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    sample = VideoSample("clip", video, 2_000)
    manifest = tmp_path / "v.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "clip", "video_path": "clip.mp4", "duration_ms": 2000}) + "\n"
    )
    seen = []
    pipeline = VideoCap(
        VLM(), LLM(), PipelineConfig(window_ms=4_000, overlap_ms=0, evidence_frames=2)
    )
    result = run(
        pipeline,
        [sample],
        Config.from_dict(_config()),
        manifest,
        tmp_path / "runs",
        run_id="progress-hook",
        on_progress=seen.append,
    )
    stages = [item.get("stage") for item in seen]
    assert "window_caption" in stages and "boundary_review" in stages and "global_caption" in stages
    review = next(
        item
        for item in seen
        if item.get("stage") == "boundary_review" and item.get("stage_details")
    )
    assert review["stage_details"]["total"] == 1
    document = json.loads((result.run_dir / "progress.json").read_text())
    assert document["phase"] == "done" and document["succeeded"] == 1


def test_should_stop_interrupts_pipeline_between_windows_without_recording_failure(tmp_path):
    from videocap.config import Config, PipelineConfig
    from videocap.pipeline import VideoCap
    from videocap.runner import run
    from videocap.structured import DIMENSIONS, VideoSample, WindowCaption

    stop = {"flag": False}
    calls = []

    class VLM:
        def caption_window(self, sample, window):
            calls.append(window.window_id)
            stop["flag"] = True  # cancel after the first window finishes
            return WindowCaption(
                window.window_id, {d: "x" for d in DIMENSIONS}, window.evidence_frames_ms
            )

        def review_event_boundary(self, sample, proposal, windows):
            raise AssertionError("should not reach boundary review")

        def caption_event(self, sample, event):
            raise AssertionError("should not reach event caption")

    class LLM:
        def propose_events(self, windows, captions):
            raise AssertionError("should not reach proposal")

        def merge_global_caption(self, windows, captions, events):
            raise AssertionError("should not reach global caption")

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    manifest = tmp_path / "v.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "clip", "video_path": "clip.mp4", "duration_ms": 6000}) + "\n"
    )
    pipeline = VideoCap(
        VLM(), LLM(), PipelineConfig(window_ms=4_000, overlap_ms=2_000, evidence_frames=2)
    )
    result = run(
        pipeline,
        [VideoSample("clip", video, 6000)],
        Config.from_dict(_config()),
        manifest,
        tmp_path / "runs",
        run_id="cancel-mid",
        should_stop=lambda: stop["flag"],
    )
    assert len(calls) == 1
    assert result.summary["interrupted"] is True
    assert result.summary["succeeded"] == 0 and result.summary["failed"] == 0
    assert not (result.run_dir / "stages/clip/window_captions.jsonl").exists()
    assert json.loads((result.run_dir / "progress.json").read_text())["phase"] == "cancelled"


def _config2():
    return {
        "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
        "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
    }


def test_api_requires_token_when_configured_and_accepts_header_bearer_or_query(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    state = AppState(root)
    state.access_token = "s3cret"
    app = _make_wsgi(state)
    assert _wsgi_call(app, "GET", "/api/runs")[0] == 401
    assert _wsgi_call(app, "GET", "/api/runs", headers={"X-VideoCap-Token": "wrong"})[0] == 401
    assert _wsgi_call(app, "GET", "/api/runs", headers={"X-VideoCap-Token": "s3cret"})[0] == 200
    assert _wsgi_call(app, "GET", "/api/runs", headers={"Authorization": "Bearer s3cret"})[0] == 200
    assert _wsgi_call(app, "GET", "/api/runs?token=s3cret")[0] == 200
    # Wrong token on a mutating call is rejected before any job is created.
    status, _, _ = _wsgi_call(
        app, "POST", "/api/jobs", {"manifest": "{}"}, headers={"X-VideoCap-Token": "nope"}
    )
    assert status == 401


def test_cross_origin_and_foreign_host_are_rejected_but_same_origin_allowed(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", summary={"run_id": "r1", "videos": 1, "succeeded": 1, "failed": 0})
    app = _make_wsgi(AppState(root))
    # requests whose Host header names a non-local host are refused
    assert _wsgi_call(app, "GET", "/api/runs", headers={"Host": "evil.example"})[0] == 403
    assert _wsgi_call(app, "GET", "/api/runs", headers={"Host": "127.0.0.1:8765"})[0] == 200
    # cross-site browser Origin is refused even if Host is localhost
    status, _, body = _wsgi_call(
        app, "POST", "/api/config/validate", {}, headers={"Origin": "http://evil.example"}
    )
    assert status == 403 and "cross-origin" in json.loads(body)["error"]
    # same-origin browser request with origin host+port is allowed
    assert (
        _wsgi_call(
            app,
            "GET",
            "/api/runs",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        )[0]
        == 200
    )
    assert (
        _wsgi_call(
            app,
            "GET",
            "/api/runs",
            headers={"Host": "localhost:8765", "Origin": "http://localhost:8765"},
        )[0]
        == 200
    )


def test_oversized_request_body_is_rejected(tmp_path):
    app = _make_wsgi(AppState(tmp_path / "runs"))
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/api/config/validate",
        "QUERY_STRING": "",
        "CONTENT_LENGTH": str(6 * 1024 * 1024),
        "wsgi.input": io.BytesIO(b""),
        "HTTP_HOST": "127.0.0.1",
    }
    chunks = []
    caps = {}

    def sr(status, headers):
        caps["status"] = int(status.split()[0])

    chunks.extend(app(environ, sr))
    assert caps["status"] == 413


def test_same_name_revisions_are_serialized_and_conflicts_detected(tmp_path):

    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original.")])
    app = _make_wsgi(AppState(root))
    body = {
        "captions": {
            **{
                n: "Original." for n in ("short", "main_object", "background", "camera", "detailed")
            },
            "short": "Edited.",
        }
    }
    # Basic save works and returns its revision number.
    status, _, raw = _wsgi_call(
        app, "PUT", "/api/runs/r1/videos/demo/revisions", {**body, "expected_revision": 0}
    )
    assert status == 200 and json.loads(raw)["revision"] == 1
    # Stale expected revision is a 409 conflict.
    status, _, raw = _wsgi_call(
        app, "PUT", "/api/runs/r1/videos/demo/revisions", {**body, "expected_revision": 0}
    )
    assert status == 409 and "revision" in json.loads(raw)["error"]
    # Matching expected revision 1 succeeds as revision 2.
    status, _, raw = _wsgi_call(
        app, "PUT", "/api/runs/r1/videos/demo/revisions", {**body, "expected_revision": 1}
    )
    assert status == 200 and json.loads(raw)["revision"] == 2


def _hold_run_lock(lock_dir, ready, release):
    from pathlib import Path

    from videocap.jobs import _run_lock

    with _run_lock(Path(lock_dir)):
        ready.set()
        release.wait(5)


def test_run_lock_blocks_other_process_and_revision_lock_serializes(tmp_path):
    import multiprocessing
    import time

    from videocap.jobs import _run_lock

    root = tmp_path / "runs" / "r1"
    root.mkdir(parents=True)

    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    release = ctx.Event()
    p = ctx.Process(target=_hold_run_lock, args=(str(root), ready, release))
    p.start()
    try:
        assert ready.wait(10)
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="locked by another process"):
            with _run_lock(root, timeout=0.2):
                pass
        assert time.monotonic() - start >= 0.15
        release.set()
        p.join(5)
        with _run_lock(root, timeout=1):
            pass  # released after the other holder exits
    finally:
        release.set()
        p.join(5)


def test_qa_job_reads_revised_annotation_not_original(tmp_path, monkeypatch):
    from videocap.qa_runner import QARunResult

    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original caption.")])
    state = AppState(root)
    app = _make_wsgi(state)
    put = {
        "captions": {
            **{
                n: "Original caption."
                for n in ("short", "main_object", "background", "camera", "detailed")
            },
            "short": "Revised caption.",
        }
    }
    assert _wsgi_call(app, "PUT", "/api/runs/r1/videos/demo/revisions", put)[0] == 200
    seen = {}

    class FakeApi:
        def generate_qa(self, annotations, **kw):
            seen["records"] = [
                json.loads(line)
                for line in Path(annotations).read_text().splitlines()
                if line.strip()
            ]
            Path(kw["output"]).write_text("{}")
            return QARunResult(
                Path(kw["output_root"]) / "run",
                Path(kw["output"]),
                None,
                {"videos": 1, "succeeded": 1, "failed": 0},
            )

    state.jobs._api = FakeApi()
    job = state.jobs.start_qa(
        run_id="r1",
        qa_root=state.qa_root,
        config_document=_config(),
        generated_questions=1,
        review_config=None,
    )
    assert state.jobs.wait(job["job_id"], timeout=3)["status"] == "done"
    assert seen["records"][0]["captions"]["short"] == "Revised caption."


def test_provider_presets_api_lists_and_returns_config(tmp_path):
    app = _make_wsgi(AppState(tmp_path / "runs"))
    status, _, body = _wsgi_call(app, "GET", "/api/providers")
    assert status == 200
    providers = json.loads(body)["providers"]
    assert any(p["name"] == "zhipu_deepseek" for p in providers)
    assert any(p["name"] == "ollama" for p in providers)
    status, _, body = _wsgi_call(app, "GET", "/api/providers/ollama")
    assert status == 200 and json.loads(body)["kind"] == "local"
    assert json.loads(body)["config"]["vlm"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert _wsgi_call(app, "GET", "/api/providers/missing")[0] == 404


def test_default_config_is_zhipu_plus_deepseek(tmp_path):
    app = _make_wsgi(AppState(tmp_path / "runs"))
    config = json.loads(_wsgi_call(app, "GET", "/api/config/defaults")[2])
    assert (
        config["vlm"]["model"] == "glm-4.6v-flash"
        and config["vlm"]["api_key_env"] == "ZHIPU_API_KEY"
    )
    assert (
        config["llm"]["model"] == "deepseek-flash"
        and config["llm"]["api_key_env"] == "DEEPSEEK_API_KEY"
    )


def test_validate_config_endpoint_warns_on_local_endpoint_with_real_key(tmp_path):
    app = _make_wsgi(AppState(tmp_path / "runs"))
    config = {
        "vlm": {
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key_env": "WRONG_KEY",
            "model": "qwen3-vl:8b",
        },
        "llm": {
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-flash",
        },
    }
    status, _, body = _wsgi_call(app, "POST", "/api/config/validate", config)
    result = json.loads(body)
    assert status == 200 and result["warnings"] and "LOCAL_API_KEY" in result["warnings"][0]
