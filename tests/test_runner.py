import json

import pytest

from videocap.config import Config
from videocap.dataset import load_manifest
from videocap.runner import run
from videocap.structured import DIMENSIONS, VideoSample


class StubPipeline:
    version = "test"

    def process(self, sample, output_dir):
        output_dir.mkdir(parents=True)
        return {"video_id": sample.video_id}


def test_runner_writes_compact_reproducibility_artifacts(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "demo", "video_path": "video.mp4", "duration_ms": 1000}) + "\n",
        encoding="utf-8",
    )
    config = Config.from_dict(
        {
            "vlm": {"base_url": "https://vlm.example/v1", "api_key_env": "VLM_KEY", "model": "v"},
            "llm": {"base_url": "https://llm.example/v1", "api_key_env": "LLM_KEY", "model": "l"},
        }
    )

    result = run(
        StubPipeline(),
        (VideoSample("demo", video, 1000),),
        config,
        manifest,
        tmp_path / "runs",
        run_id="test-run",
    )

    assert result.summary["succeeded"] == 1
    assert {path.name for path in result.run_dir.iterdir()} == {
        "annotations.jsonl",
        "config.json",
        "failures.jsonl",
        "manifest.json",
        "stages",
        "summary.json",
        "progress.json",
    }
    resolved = json.loads((result.run_dir / "config.json").read_text(encoding="utf-8"))
    assert resolved["vlm"]["api_key_env"] == "VLM_KEY"
    assert "api_key" not in resolved["vlm"]


def _valid_record(sample):
    return {
        "schema_version": "videocap/v0.2",
        "video_id": sample.video_id,
        "duration_ms": sample.duration_ms,
        "captions": {name: f"{name} caption" for name in DIMENSIONS},
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": sample.duration_ms,
                "evidence_frames_ms": [0, sample.duration_ms - 1],
                "caption": "An event.",
            }
        ],
    }


class FlakyPipeline:
    version = "test"

    def __init__(self):
        self.calls = []
        self.failed_once = set()

    def process(self, sample, output_dir):
        self.calls.append(sample.video_id)
        output_dir.mkdir(parents=True)
        if sample.video_id == "b" and "b" not in self.failed_once:
            self.failed_once.add("b")
            (output_dir / "partial.txt").write_text("partial", encoding="utf-8")
            raise RuntimeError("transient")
        return _valid_record(sample)


def _resume_fixture(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.mp4").write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"video_id": name, "video_path": f"{name}.mp4", "duration_ms": 1000})
            for name in ("a", "b")
        )
        + "\n",
        encoding="utf-8",
    )
    config = Config.from_dict(
        {
            "vlm": {"base_url": "https://vlm.example/v1", "api_key_env": "VLM_KEY", "model": "v"},
            "llm": {"base_url": "https://llm.example/v1", "api_key_env": "LLM_KEY", "model": "l"},
        }
    )
    return manifest, load_manifest(manifest), config


def test_resume_skips_completed_videos_and_retries_failures(tmp_path):
    manifest, samples, config = _resume_fixture(tmp_path)
    pipeline = FlakyPipeline()

    first = run(
        pipeline,
        samples,
        config,
        manifest,
        tmp_path / "runs",
        run_id="resume-run",
    )

    assert first.summary["succeeded"] == 1
    assert first.summary["failed"] == 1
    assert pipeline.calls == ["a", "b"]
    saved = [
        json.loads(line)["video_id"]
        for line in (first.run_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert saved == ["a"]
    assert "b" in (first.run_dir / "failures.jsonl").read_text(encoding="utf-8")
    assert (first.run_dir / "stages/b/partial.txt").exists()

    second = run(
        pipeline,
        samples,
        config,
        manifest,
        tmp_path / "runs",
        run_id="resume-run",
        resume=True,
    )

    assert second.summary["succeeded"] == 2
    assert second.summary["failed"] == 0
    assert pipeline.calls == ["a", "b", "b"]
    saved = [
        json.loads(line)["video_id"]
        for line in (second.run_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert saved == ["a", "b"]
    assert (second.run_dir / "failures.jsonl").read_text(encoding="utf-8") == ""
    assert not (second.run_dir / "stages/b/partial.txt").exists()
    archived = list((second.run_dir / "attempts").iterdir())
    assert len(archived) == 1
    assert (archived[0] / "partial.txt").exists()


def test_resume_requires_an_explicit_run_id(tmp_path):
    manifest, samples, config = _resume_fixture(tmp_path)

    with pytest.raises(ValueError, match="explicit run_id"):
        run(FlakyPipeline(), samples, config, manifest, tmp_path / "runs", resume=True)


def test_resume_rejects_a_changed_manifest(tmp_path):
    manifest, samples, config = _resume_fixture(tmp_path)
    runs = tmp_path / "runs"
    run(FlakyPipeline(), samples, config, manifest, runs, run_id="resume-run")
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="manifest sha256"):
        run(
            FlakyPipeline(),
            samples,
            config,
            manifest,
            runs,
            run_id="resume-run",
            resume=True,
        )


def test_resume_rejects_a_changed_config(tmp_path):
    manifest, samples, config = _resume_fixture(tmp_path)
    runs = tmp_path / "runs"
    run(FlakyPipeline(), samples, config, manifest, runs, run_id="resume-run")
    changed = Config.from_dict(
        {
            "vlm": {"base_url": "https://vlm.example/v1", "api_key_env": "VLM_KEY", "model": "v"},
            "llm": {"base_url": "https://llm.example/v1", "api_key_env": "LLM_KEY", "model": "l"},
            "pipeline": {"window_ms": 23_000},
        }
    )

    with pytest.raises(ValueError, match="config does not match"):
        run(
            FlakyPipeline(),
            samples,
            changed,
            manifest,
            runs,
            run_id="resume-run",
            resume=True,
        )
