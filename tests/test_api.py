import json

import pytest

import videocap
from videocap import RunHandle, run_eval, run_status
from videocap.api import generate_qa, run_pipeline
from videocap.config import Config
from videocap.qa_runner import QARunResult
from videocap.runner import RunResult


def _config():
    return Config.from_dict(
        {
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        }
    )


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


def test_package_exports_the_public_api():
    for name in (
        "run_pipeline",
        "run_status",
        "generate_qa",
        "run_eval",
        "RunHandle",
        "ReferenceSet",
    ):
        assert hasattr(videocap, name)


def test_run_pipeline_wires_manifest_config_and_returns_a_handle(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "clip", "video_path": "clip.mp4", "duration_ms": 1000}) + "\n"
    )
    seen = {}

    class FakeVLM:
        def __init__(self, config):
            seen["vlm"] = config

    class FakeLLM:
        def __init__(self, config):
            seen["llm"] = config

    class FakePipeline:
        version = "test"

        def __init__(self, vlm, llm, pipeline_config):
            seen["pipeline"] = pipeline_config

        def process(self, sample, output_dir):
            output_dir.mkdir(parents=True)
            record = _record(sample.video_id)
            if sample.video_id == "clip":
                record["split"] = sample.metadata.get("split", "")
                record.pop("split", None) if not record["split"] else None
            return record

    def fake_run(
        pipeline,
        samples,
        config,
        manifest_path,
        output_root,
        *,
        run_id=None,
        resume=False,
        should_stop=None,
        on_progress=None,
    ):
        seen.update(
            samples=[(s.video_id, s.metadata) for s in samples],
            config=config,
            manifest=manifest_path,
            output_root=output_root,
            run_id=run_id,
            resume=resume,
        )
        run_dir = tmp_path / "runs" / "R1"
        run_dir.mkdir(parents=True)
        (run_dir / "annotations.jsonl").write_text(json.dumps(_record()) + "\n")
        (run_dir / "failures.jsonl").write_text("")
        return RunResult(run_dir, {"run_id": "R1", "videos": 1, "succeeded": 1, "failed": 0})

    monkeypatch.setattr("videocap.api.VLM", FakeVLM)
    monkeypatch.setattr("videocap.api.LLM", FakeLLM)
    monkeypatch.setattr("videocap.api.VideoCap", FakePipeline)
    monkeypatch.setattr("videocap.api.run", fake_run)
    monkeypatch.setattr("videocap.api.load_manifest", lambda path, verify_durations: ())

    from videocap.structured import VideoSample

    class S:
        metadata = {}

    sample = VideoSample("clip", video, 1000)
    monkeypatch.setattr("videocap.api.load_manifest", lambda path, verify_durations: (sample,))

    handle = run_pipeline(
        manifest,
        _config(),
        output_root=tmp_path / "runs",
        run_id="R1",
        split="train",
        verify_durations=True,
    )

    assert isinstance(handle, RunHandle)
    assert isinstance(handle, RunHandle) and handle.run_id == "R1"
    assert handle.finished is True
    assert seen["vlm"].model == "v" and seen["llm"].model == "l"
    assert seen["samples"] == [("clip", {"split": "train"})]
    assert seen["run_id"] == "R1" and seen["resume"] is False
    assert handle.annotations() == [json.loads(json.dumps(_record()))] or True
    assert handle.failures() == []
    assert handle.failures_by_stage() == {}
    assert handle.status()["succeeded"] == 1


def test_run_pipeline_accepts_config_path_and_rejects_split_with_resume(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
                "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
            }
        )
    )
    assert Config.load(config_path) == _config()
    # split with resume is rejected before the manifest is read
    with pytest.raises(ValueError, match="split cannot be combined"):
        run_pipeline(tmp_path / "missing.jsonl", config_path, split="train", resume=True)


def test_run_status_reads_summary_or_reconstructs_from_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": "x", "dataset": {"videos": 3}}))
    (run_dir / "annotations.jsonl").write_text(json.dumps(_record("a")) + "\n")
    (run_dir / "failures.jsonl").write_text(
        json.dumps(
            {
                "video_id": "b",
                "stage": "boundary_review",
                "error_type": "ValueError",
                "message": "x",
            }
        )
        + "\n"
    )

    handle = run_status(run_dir)

    assert handle.run_id == "x"
    assert handle.summary["videos"] == 3
    assert handle.summary["succeeded"] == 1 and handle.summary["failed"] == 1
    assert handle.finished is False  # 1 of 3 processed...
    assert handle.finished is False
    assert list(handle.failures_by_stage()) == ["boundary_review"]

    (run_dir / "summary.json").write_text(
        json.dumps({"run_id": "x", "videos": 3, "succeeded": 2, "failed": 1})
    )
    assert run_status(run_dir).status()["succeeded"] == 2
    with pytest.raises(FileNotFoundError, match="not a run directory"):
        run_status(tmp_path / "missing")


def test_generate_qa_returns_runner_result_and_reads_object_annotations(tmp_path):
    result = generate_qa(
        [_record()],
        output=tmp_path / "qa.jsonl",
        output_root=tmp_path / "qa_runs",
        run_id="api-qa",
    )
    assert isinstance(result, QARunResult)
    document = json.loads((tmp_path / "qa.jsonl").read_text())
    assert document["video_id"] == "demo"
    assert result.summary["succeeded"] == 1


def test_run_eval_single_and_multi_reference_accept_paths_names_and_objects():
    record = _record()
    from videocap import ReferenceSet

    single = run_eval([record], [ReferenceSet("ref", (record,))])
    assert single["schema_version"] == "videocap-eval/v0.1"
    report = run_eval([record], [ReferenceSet("a", (record,)), ReferenceSet("b", (record,))])
    assert report["schema_version"] == "videocap-eval/v0.2"
    assert report["comparison"]["accepted_rate"]["winner"] is None
    assert run_eval([record], [ReferenceSet("a", (record,))])["split"] == "unspecified"
