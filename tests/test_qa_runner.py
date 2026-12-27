import json

import pytest

from videocap.qa_runner import run_qa


def _record(video_id, caption="The rabbit wakes up, then walks into a meadow."):
    return {
        "schema_version": "videocap/v0.2",
        "video_id": video_id,
        "duration_ms": 10_000,
        "captions": {
            name: caption for name in ("short", "main_object", "background", "camera", "detailed")
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 1_000,
                "end_ms": 4_000,
                "evidence_frames_ms": [1_500, 3_500],
                "caption": caption,
            }
        ],
    }


class _Chat:
    def __init__(self, fail_once=()):
        self.fail_once = set(fail_once)
        self.failed = set()
        self.calls = 0
        self.prompts = []
        self.max_parse_retries = 0
        self.max_tokens = 5000
        self.model = "m"
        self.extra_body = {}

    def complete_parsed(self, messages, *, max_tokens, parse):
        self.calls += 1
        prompt = str(messages[0]["content"])
        self.prompts.append(prompt)
        current = next(
            (tag for tag in self.fail_once if tag in prompt and tag not in self.failed),
            None,
        )
        if current is not None:
            self.failed.add(current)
            raise RuntimeError(f"LLM rejected {current}")
        reply = json.dumps(
            [
                {
                    "task": "temporal_reasoning",
                    "question": f"Question {self.calls}?",
                    "answer": "The rabbit walks into a meadow.",
                    "event_ids": ["event_0000"],
                    "evidence_frames_ms": [2_000],
                }
            ]
        )
        # Mirror tagged event ids so resumed videos cite a known event.
        for tag in ("videocap:a", "videocap:b"):
            if f"event_0000_{tag}" in prompt:
                reply = reply.replace('"event_0000"', f'"event_0000_{tag}"')
        return parse(reply)


class _LLM:
    def __init__(self, chat):
        self.chat = chat


def _read_outputs(result):
    qa = [json.loads(line) for line in result.annotations.read_text(encoding="utf-8").splitlines()]
    failures = [
        json.loads(line)
        for line in (result.run_dir / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return qa, failures


def test_qa_run_checkpoints_outputs_and_resume_continues_after_failure(tmp_path):
    records = [_record("a"), _record("b"), _record("c")]

    # Tag video b's event id so the fake chat knows which prompt it is answering.
    records[1]["events"][0]["event_id"] = "event_0000_videocap:b"
    chat = _Chat({"videocap:b"})
    first = run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "qa-report.json",
        generate_llm=_LLM(chat),
        generated_questions=1,
        output_root=tmp_path / "qa_runs",
        run_id="batch",
    )

    qa, failures = _read_outputs(first)
    # a succeeded, b failed (adapter retries are mocked at complete_parsed), c still ran.
    assert [doc["video_id"] for doc in qa] == ["a", "c"]
    assert [item["video_id"] for item in failures] == ["b"]
    assert first.summary["succeeded"] == 2 and first.summary["failed"] == 1
    assert tmp_path / "qa.jsonl" == first.annotations
    report = json.loads((tmp_path / "qa-report.json").read_text(encoding="utf-8"))
    assert [video["video_id"] for video in report["videos"]] == ["a", "c"]

    calls_before_resume = chat.calls
    second = run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "qa-report.json",
        generate_llm=_LLM(chat),
        generated_questions=1,
        output_root=tmp_path / "qa_runs",
        run_id="batch",
        resume=True,
    )

    qa, failures = _read_outputs(second)
    assert [doc["video_id"] for doc in qa] == ["a", "b", "c"]
    assert failures == []
    # Only the failed video was sent to the model on resume.
    assert chat.calls == calls_before_resume + 1
    assert second.summary["succeeded"] == 3 and second.summary["failed"] == 0


def test_qa_run_stops_after_max_consecutive_failures_and_can_be_resumed(tmp_path):
    records = [_record("a"), _record("b"), _record("c")]

    records[0]["events"][0]["event_id"] = "event_0000_videocap:a"
    records[1]["events"][0]["event_id"] = "event_0000_videocap:b"
    chat = _Chat({"videocap:a", "videocap:b"})
    first = run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        generate_llm=_LLM(chat),
        generated_questions=1,
        output_root=tmp_path / "qa_runs",
        run_id="stop",
        max_batch_failures=2,
    )

    assert first.summary["stopped_early"] is True
    assert first.summary["succeeded"] == 0
    assert first.summary["failed"] == 2
    assert chat.calls == 2

    second = run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        generate_llm=_LLM(chat),
        generated_questions=1,
        output_root=tmp_path / "qa_runs",
        run_id="stop",
        resume=True,
    )
    qa, failures = _read_outputs(second)
    assert second.summary["stopped_early"] is False
    assert [doc["video_id"] for doc in qa] == ["a", "b", "c"]
    assert failures == []


def test_qa_resume_requires_run_id_and_matching_inputs(tmp_path):
    records = [_record("a")]
    with pytest.raises(ValueError, match="explicit run_id"):
        run_qa(records, output=tmp_path / "qa.jsonl", output_root=tmp_path / "qa_runs", resume=True)
    with pytest.raises(ValueError, match="positive"):
        run_qa(records, output=tmp_path / "qa.jsonl", generated_questions=0)
    with pytest.raises(ValueError, match="max_batch_failures"):
        run_qa(records, output=tmp_path / "qa.jsonl", max_batch_failures=0)

    run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        split="train",
        output_root=tmp_path / "qa_runs",
        run_id="r1",
    )
    with pytest.raises(ValueError, match="input annotations"):
        run_qa(
            [_record("a", "Other caption.")],
            output=tmp_path / "qa.jsonl",
            split="train",
            output_root=tmp_path / "qa_runs",
            run_id="r1",
            resume=True,
        )
    with pytest.raises(ValueError, match="settings"):
        run_qa(
            records,
            output=tmp_path / "qa.jsonl",
            split="test",
            output_root=tmp_path / "qa_runs",
            run_id="r1",
            resume=True,
        )
    with pytest.raises(ValueError, match="different paths"):
        run_qa(
            records,
            output=tmp_path / "same",
            report=tmp_path / "same",
            output_root=tmp_path / "qa_runs",
        )
    with pytest.raises(ValueError, match="duplicate video_id"):
        run_qa(
            [_record("a"), _record("a")],
            output=tmp_path / "qa.jsonl",
            output_root=tmp_path / "qa_runs",
        )


def test_qa_cli_resume_and_failure_summary(tmp_path, capsys, monkeypatch):
    records = [_record("a"), _record("b")]
    records[1]["events"][0]["event_id"] = "event_0000_videocap:b"
    source = tmp_path / "annotations.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    chat = _Chat({"videocap:b"})
    monkeypatch.setattr("videocap.cli.LLM", lambda config: type("Stub", (), {"chat": chat})())
    config = tmp_path / "config.json"
    config.write_text(
        '{"vlm": {"base_url": "https://v/v1", "api_key_env": "K", "model": "v"}, '
        '"llm": {"base_url": "https://l/v1", "api_key_env": "K", "model": "m"}}',
        encoding="utf-8",
    )
    from videocap import cli

    common = [
        "qa",
        str(source),
        "--output",
        str(tmp_path / "qa.jsonl"),
        "--output-root",
        str(tmp_path / "qa_runs"),
        "--run-id",
        "cli-run",
        "--config",
        str(config),
        "--generated-questions",
        "1",
    ]
    assert cli.main(common) == 0
    err = capsys.readouterr().err
    assert "1/2 videos succeeded, 1 failed" in err
    assert "failures.jsonl" in err and "--resume" in err
    assert (tmp_path / "qa_runs/cli-run/failures.jsonl").read_text(encoding="utf-8")

    calls_before_resume = chat.calls
    assert cli.main([*common, "--resume"]) == 0
    err = capsys.readouterr().err
    assert "2/2 videos succeeded, 0 failed" in err
    assert chat.calls == calls_before_resume + 1
    with pytest.raises(ValueError, match="generated-questions"):
        cli.main([*common, "--generated-questions", "0"])


def test_keyboard_interrupt_saves_summary_flag_and_completed_results(tmp_path):
    records = [_record("a"), _record("b"), _record("c")]

    class InterruptOnSecond(_Chat):
        def __init__(self):
            super().__init__(set())
            self.calls_on = 0

        def complete_parsed(self, messages, *, max_tokens, parse):
            self.calls_on += 1
            if self.calls_on == 2:
                raise KeyboardInterrupt()
            return super().complete_parsed(messages, max_tokens=max_tokens, parse=parse)

    chat = InterruptOnSecond()
    result = run_qa(
        records,
        output=tmp_path / "qa.jsonl",
        generate_llm=_LLM(chat),
        generated_questions=1,
        output_root=tmp_path / "qa_runs",
        run_id="interrupted",
    )

    assert result.summary["interrupted"] is True
    assert result.summary["stopped_early"] is False
    assert result.summary["succeeded"] == 1
    assert result.summary["failed"] == 0
    qa, failures = _read_outputs(result)
    assert [doc["video_id"] for doc in qa] == ["a"]
    assert failures == []
    summary_disk = json.loads((result.run_dir / "summary.json").read_text())
    assert summary_disk["interrupted"] is True


def test_cli_qa_reports_how_to_continue_after_interrupt(capsys):
    from types import SimpleNamespace

    from videocap.cli import _format_qa_report

    line = _format_qa_report(
        SimpleNamespace(
            run_dir="/tmp/qa_runs/r1",
            summary={
                "run_id": "r1",
                "videos": 3,
                "succeeded": 1,
                "failed": 0,
                "stopped_early": False,
                "interrupted": True,
            },
        )
    )
    assert "interrupted" in line and "--run-id r1 --resume" in line
    assert capsys.readouterr().err == ""
