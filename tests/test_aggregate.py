import json

import pytest

from videocap.aggregate import (
    aggregate_eval_reports,
    aggregate_qa_reports,
    render_qa_summary_markdown,
    render_summary,
)
from videocap.cli import main


def _qa_report(video_id, *, rejected=1, model="m", grounding=0.5):
    return {
        "schema_version": "videocap-qa-report/v0.1",
        "videos": [
            {
                "video_id": video_id,
                "split": "test",
                "examples": 4,
                "rejected_total": rejected,
                "rejected_by_reason": {"weak_grounding": rejected},
                "answer_grounding_f1": {f"{video_id}__generated_0000": grounding},
                "duplicate_questions": [],
                "reviews": {
                    f"{video_id}__generated_0000": {
                        "verdict": "supported" if grounding >= 0.5 else "unsupported",
                        "reason": "checked",
                        "model": model,
                    }
                },
            }
        ],
    }


def test_aggregate_qa_reports_across_runs_and_models(tmp_path):
    for run, video, score in (("run_a", "v1", 0.4), ("run_b", "v2", 0.8)):
        directory = tmp_path / run
        directory.mkdir()
        (directory / "annotations.jsonl").write_text("{}")
        (directory / "qa-report.json").write_text(json.dumps(_qa_report(video, grounding=score)))
    report = aggregate_qa_reports([tmp_path / "run_a", tmp_path / "run_b"])
    assert report["schema_version"] == "videocap-qa-summary/v0.1"
    assert report["runs"] == 2 and report["videos"] == 2 and report["examples"] == 8
    assert report["rejected_total"] == 2 and report["rejected_by_reason"] == {"weak_grounding": 2}
    assert (
        report["grounding_f1"]["mean"] == pytest.approx(0.6)
        and report["grounding_f1"]["min"] == 0.4
    )
    assert report["reviews"] == {"supported": 1, "unsupported": 1, "uncertain": 0}
    assert report["reviewed_videos"] == 2 and report["unreviewed_videos"] == 0
    assert [record["run_id"] for record in report["records"]] == ["run_a", "run_b"]
    assert "VideoCap QA summary" in render_qa_summary_markdown(report)
    assert "run_a" in render_summary(report, "csv")


def test_aggregate_resolves_latest_pointer_and_rejects_duplicates(tmp_path):
    directory = tmp_path / "run_a"
    directory.mkdir()
    (directory / "annotations.jsonl").write_text("{}")
    reports = directory / "qa_reports"
    reports.mkdir()
    older = reports / "qa-report__old.json"
    newer = reports / "qa-report__new.json"
    older.write_text(json.dumps(_qa_report("v1", grounding=0.1)))
    newer.write_text(json.dumps(_qa_report("v1", grounding=0.9)))
    (reports / "latest.json").write_text(
        json.dumps({"created_at": "2026-01-02", "report": str(newer)})
    )
    (reports / "latest.none.json").write_text(
        json.dumps({"created_at": "2026-01-01", "review_requested": False})
    )
    report = aggregate_qa_reports([directory])
    assert report["runs"] == 1 and report["grounding_f1"]["mean"] == 0.9
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_qa_reports([older, newer])


def test_aggregate_same_report_is_not_double_counted(tmp_path):
    directory = tmp_path / "run_a"
    directory.mkdir()
    (directory / "annotations.jsonl").write_text("{}")
    report_path = directory / "qa-report.json"
    report_path.write_text(json.dumps(_qa_report("v1")))
    report = aggregate_qa_reports([directory, report_path])
    assert report["runs"] == 1 and report["videos"] == 1


def test_aggregate_skips_runs_without_reports_and_directory_inputs(tmp_path):
    a = tmp_path / "run_a"
    b = tmp_path / "run_b"
    a.mkdir()
    b.mkdir()
    (a / "annotations.jsonl").write_text("{}")
    (b / "annotations.jsonl").write_text("{}")
    (a / "qa-report.json").write_text(json.dumps(_qa_report("v1")))
    report = aggregate_qa_reports([tmp_path])
    assert report["runs"] == 1 and report["records"][0]["run_id"] == "run_a"


def test_cli_qa_report_and_eval_report(tmp_path):
    inputs = []
    for run, video in (("a", "v1"), ("b", "v2")):
        directory = tmp_path / run
        directory.mkdir()
        (directory / "annotations.jsonl").write_text("{}")
        (directory / "qa-report.json").write_text(json.dumps(_qa_report(video)))
        inputs.append(str(directory))
    out = tmp_path / "summary.json"
    assert main(["qa-report", *inputs, "--output", str(out)]) == 0
    summary = json.loads(out.read_text())
    assert summary["videos"] == 2 and summary["rejected_total"] == 2
    assert (
        main(["qa-report", inputs[0], "--output", str(tmp_path / "s.md"), "--format", "markdown"])
        == 0
    )
    assert "QA summary" in (tmp_path / "s.md").read_text()

    evals = []
    for run, f1 in (("a", 0.4), ("b", 0.8)):
        path = tmp_path / f"{run}.eval.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": "videocap-eval/v0.1",
                    "split": "test",
                    "videos": 2,
                    "accepted": 1,
                    "aggregate": {
                        **{
                            "caption_f1_by_dimension." + d: f1
                            for d in ("short", "main_object", "background", "camera", "detailed")
                        },
                        "caption_f1": f1,
                    },
                }
            )
        )
        evals.append(str(path))
    evout = tmp_path / "eval-summary.json"
    assert main(["eval-report", *evals, "--output", str(evout)]) == 0
    eval_summary = json.loads(evout.read_text())
    assert (
        eval_summary["runs"] == 2 and eval_summary["videos"] == 4 and eval_summary["accepted"] == 2
    )
    assert eval_summary["metrics_mean"]["caption_f1_by_dimension.short"] == pytest.approx(0.6)
    assert aggregate_eval_reports([tmp_path / "a.eval.json"])["metric_max"]["caption_f1"] == 0.4


def test_qa_and_eval_aggregation_rejects_invalid_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "unknown", "videos": []}))
    with pytest.raises(ValueError):
        aggregate_qa_reports([bad])
    with pytest.raises(ValueError):
        aggregate_eval_reports([bad])
    with pytest.raises(FileNotFoundError):
        aggregate_qa_reports([tmp_path / "missing"])
    with pytest.raises(ValueError, match="unsupported"):
        render_summary({"schema_version": "unknown"}, "csv")
