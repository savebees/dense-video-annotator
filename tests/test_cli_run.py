import json

import pytest

from videocap.cli import main


def test_run_cli_checks_durations_before_creating_clients(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "clip", "video_path": "clip.mp4", "duration_ms": 10_000}) + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
                "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
            }
        ),
        encoding="utf-8",
    )
    built = []
    monkeypatch.setattr("videocap.media.video_duration_ms", lambda path: 2_000)
    monkeypatch.setattr("videocap.cli.VLM", lambda config: built.append("vlm"))
    monkeypatch.setattr("videocap.cli.LLM", lambda config: built.append("llm"))
    monkeypatch.delenv("V_KEY", raising=False)
    monkeypatch.delenv("L_KEY", raising=False)

    with pytest.raises(ValueError, match="duration mismatch"):
        main(
            [
                "run",
                str(manifest),
                "--config",
                str(config_path),
                "--output-root",
                str(tmp_path / "runs"),
            ]
        )

    assert built == []
    assert not (tmp_path / "runs").exists()


def test_run_cli_prints_stage_summary_only_when_something_failed(capsys):
    from types import SimpleNamespace

    from videocap.cli import _format_run_report

    result = SimpleNamespace(
        run_dir="/tmp/runs/r1",
        summary={
            "run_id": "r1",
            "videos": 3,
            "succeeded": 2,
            "failed": 1,
            "failures": {
                "by_stage": {"boundary_review": 1},
                "by_error_type": {"ValueError": 1},
            },
        },
    )
    text = _format_run_report(result)
    assert "2/3 videos succeeded, 1 failed" in text
    assert "failed by stage: boundary_review x1" in text
    assert "failed by error type: ValueError x1" in text
    assert "--resume" in text and "failures.jsonl" in text

    ok = SimpleNamespace(
        run_dir="/tmp/runs/r1",
        summary={
            "run_id": "r1",
            "videos": 1,
            "succeeded": 1,
            "failed": 0,
            "failures": {"by_stage": {}, "by_error_type": {}},
        },
    )
    assert _format_run_report(ok) == "run r1: 1/1 videos succeeded, 0 failed"
    assert "failed" not in capsys.readouterr().err
