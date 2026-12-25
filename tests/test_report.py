import csv
import io
import json

import pytest

from videocap.cli import main
from videocap.report import render_csv, render_eval_rows, render_markdown, render_report


def _record(video_id, caption):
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


def _single_report():
    from videocap.eval import evaluate_dataset

    candidate = _record("a", "A rabbit hops.")
    reference = _record("a", "A rabbit hops over grass.")
    return evaluate_dataset([candidate], [reference], split="test")


def _multi_report():
    from videocap.eval import ReferenceSet, evaluate_references

    candidate = _record("a", "A rabbit hops.")
    refs = [
        ReferenceSet("strict", (_record("a", "A rabbit hops over tall grass."),)),
        ReferenceSet("lenient", (_record("a", "A rabbit hops."),)),
    ]
    return evaluate_references([candidate], refs, split="test")


def test_single_report_rows_include_per_video_metrics_and_aggregate_tail():
    fields, rows = render_eval_rows(_single_report())
    assert rows[0]["kind"] == "video" and rows[0]["video_id"] == "a"
    assert rows[0]["accepted"] is True
    assert rows[-1]["kind"] == "aggregate" and rows[-1]["name"] == "aggregate"
    assert "global_caption_f1" in fields and "caption_f1_short" in fields
    assert "kind" in fields and "video_id" in fields


def test_multi_report_rows_include_each_reference_aggregate_and_each_video():
    fields, rows = render_eval_rows(_multi_report())
    assert [row["name"] for row in rows if row["kind"] == "reference"] == ["strict", "lenient"]
    video_rows = [row for row in rows if row["kind"] == "video"]
    assert [(row["video_id"], row["name"]) for row in video_rows] == [
        ("a", "strict"),
        ("a", "lenient"),
    ]
    assert "accepted_rate" in fields
    assert all(row["accepted_rate"] != "" for row in rows if row["kind"] == "reference")


def test_csv_roundtrips_with_header_and_boolean_cells():
    report = _multi_report()
    parsed = list(csv.DictReader(io.StringIO(render_csv(report))))
    assert len(parsed) == 4
    assert parsed[0]["kind"] == "reference"
    assert parsed[0]["name"] == "strict"
    assert parsed[1]["name"] == "lenient"
    assert parsed[2] == {
        **parsed[2],
        "kind": "video",
        "video_id": "a",
        "name": "strict",
        "accepted": "true",
    }


def test_markdown_contains_split_headers_tables_and_multi_reference_winners():
    single = render_markdown(_single_report())
    assert single.startswith("# VideoCap evaluation — split `test`")
    assert "| kind |" in single
    assert "| video | a |" in single
    assert "Videos: 1" in single

    multi = render_markdown(_multi_report())
    assert "Best reference per metric" in multi
    assert "global_caption_f1: lenient" in multi
    assert "accepted_rate: tie" in multi
    assert "| — |" not in multi.splitlines()[0]


def test_render_report_rejects_unknown_format():
    with pytest.raises(ValueError, match="unsupported report format"):
        render_report(_single_report(), "xml")


def test_cli_eval_writes_csv_and_markdown_files(tmp_path):
    from videocap.io import atomic_write_jsonl

    candidate_path = tmp_path / "candidates.jsonl"
    ref_a = tmp_path / "a.jsonl"
    ref_b = tmp_path / "b.jsonl"
    atomic_write_jsonl(candidate_path, [_record("a", "A rabbit hops.")])
    atomic_write_jsonl(ref_a, [_record("a", "A rabbit hops over grass.")])
    atomic_write_jsonl(ref_b, [_record("a", "A rabbit hops over tall grass.")])

    csv_path = tmp_path / "report.csv"
    md_path = tmp_path / "report.md"
    assert (
        main(
            [
                "eval",
                str(candidate_path),
                str(ref_a),
                f"other={ref_b}",
                "--output",
                str(csv_path),
                "--format",
                "csv",
            ]
        )
        == 0
    )
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert [row["name"] for row in rows if row["kind"] == "reference"] == ["a", "other"]
    assert not list(tmp_path.glob("*.tmp"))

    assert (
        main(
            [
                "eval",
                str(candidate_path),
                str(ref_a),
                f"other={ref_b}",
                "--output",
                str(md_path),
                "--format",
                "markdown",
            ]
        )
        == 0
    )
    assert "Best reference per metric" in md_path.read_text(encoding="utf-8")

    json_path = tmp_path / "report.json"
    assert main(["eval", str(candidate_path), str(ref_a), "--output", str(json_path)]) == 0
    assert (
        json.loads(json_path.read_text(encoding="utf-8"))["schema_version"] == "videocap-eval/v0.1"
    )


def _dimension_report():
    from videocap.eval import ReferenceSet, evaluate_references

    candidate = {
        "schema_version": "videocap/v0.2",
        "video_id": "a",
        "duration_ms": 1_000,
        "captions": {
            "short": "A rabbit hops.",
            "main_object": "A rabbit hops over grass.",
            "background": "A green meadow.",
            "camera": "A wide static shot.",
            "detailed": "A rabbit hops over grass.",
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": 1_000,
                "evidence_frames_ms": [0, 999],
                "caption": "A rabbit hops over grass.",
            }
        ],
    }
    strict = {
        **candidate,
        "captions": {
            "short": "A rabbit jumps.",
            "main_object": "A rabbit hops over grass.",
            "background": "A wide meadow with trees.",
            "camera": "A fast pan.",
            "detailed": "A rabbit hops over grass.",
        },
    }
    lenient = {
        **candidate,
        "captions": {name: "A rabbit hops over grass." for name in candidate["captions"]},
    }
    return evaluate_references(
        [candidate],
        [ReferenceSet("strict", (strict,)), ReferenceSet("lenient", (lenient,))],
        split="test",
    )


def test_csv_includes_dimension_columns_for_single_and_multi_reference_reports():
    single_fields, single_rows = render_eval_rows(_single_report())
    for dimension in ("short", "main_object", "background", "camera", "detailed"):
        assert f"caption_f1_{dimension}" in single_fields
    assert single_rows[-1]["caption_f1_short"] == pytest.approx(single_rows[0]["caption_f1_short"])

    fields, rows = render_eval_rows(_dimension_report())
    for dimension in ("short", "main_object", "background", "camera", "detailed"):
        assert f"caption_f1_{dimension}" in fields
    reference_rows = [row for row in rows if row["kind"] == "reference"]
    assert {name: reference_rows[0][name] for name in ("name", "caption_f1_short")}[
        "name"
    ] == "strict"
    assert reference_rows[0]["caption_f1_camera"] != reference_rows[1]["caption_f1_camera"]
    camera_cell = _dimension_report()["comparison"]["caption_f1_by_dimension.camera"]
    assert camera_cell["best_value"] == max(camera_cell["values"].values())
    assert rows[-1]["caption_f1_background"] is not None


def test_markdown_lists_macro_dimension_scores_and_reference_comparison():
    single = render_markdown(_dimension_report())
    assert "Caption F1 by dimension (macro mean per reference):" in single
    assert "| dimension | strict | lenient | best |" in single
    assert "| short |" in single and "| detailed |" in single

    one = render_markdown(_single_report())
    assert "Caption F1 by dimension (macro mean):" in one
    assert "- short:" in one and "- detailed:" in one
