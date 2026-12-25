import json
from importlib.resources import files

import jsonschema
import pytest

from videocap.cli import main
from videocap.eval import ReferenceSet, evaluate_dataset, evaluate_references
from videocap.io import atomic_write_jsonl
from videocap.schema import load_qa_schema, load_schema

MULTI_SCHEMA = json.loads(
    files("videocap.schemas")
    .joinpath("videocap-eval-multi.schema.json")
    .read_text(encoding="utf-8")
)


def _record(video_id, caption):
    return {
        "schema_version": "videocap/v0.2",
        "video_id": video_id,
        "duration_ms": 1_000,
        "captions": {
            "short": caption,
            "main_object": caption,
            "background": caption,
            "camera": caption,
            "detailed": caption,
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


def _sets():
    candidates = [_record("a", "A rabbit hops over grass."), _record("b", "A cat sleeps.")]
    strict = ReferenceSet(
        "strict",
        (
            _record("b", "A cat is sleeping on a mat."),
            _record("a", "A rabbit hops over grass."),
        ),
    )
    lenient = ReferenceSet(
        "lenient",
        (_record("a", "A rabbit hops."), _record("b", "A cat sleeps.")),
    )
    return candidates, strict, lenient


def test_evaluate_references_compares_named_references_and_preserves_schema():
    candidates, strict, lenient = _sets()

    report = evaluate_references(candidates, [strict, lenient], split="dev")

    assert report["schema_version"] == "videocap-eval/v0.2"
    assert report["split"] == "dev"
    assert report["videos"] == 2
    assert [entry["name"] for entry in report["references"]] == ["strict", "lenient"]
    jsonschema.Draft202012Validator(MULTI_SCHEMA).validate(report)

    assert [entry["name"] for entry in report["references"]] == ["strict", "lenient"]
    assert report["references"][0]["videos"] == len(candidates) == report["references"][1]["videos"]
    assert report["references"][0]["videos"] == 2
    # The lenient reference accepts both candidate captions; the strict one rejects the
    # cat caption, so the acceptance rate favors lenient while higher-is-better metrics
    # (caption F1) also prefer lenient's wording agreement.
    assert report["comparison"]["accepted_rate"]["winner"] == "lenient"
    assert report["comparison"]["global_caption_f1"]["winner"] == "lenient"
    assert report["comparison"]["global_caption_f1"]["direction"] == "higher_is_better"
    assert report["comparison"]["hallucination"]["direction"] == "lower_is_better"
    assert report["references"][0]["accepted"] == 1
    assert report["references"][1]["accepted"] == 2
    assert len(report["comparison"]["hallucination"]["values"]) == 2
    assert all(
        entry.keys() >= {"name", "videos", "accepted", "aggregate", "records"}
        for entry in report["references"]
    )


def test_evaluate_references_matches_evaluate_dataset_per_reference_aggregates():
    candidates, strict, lenient = _sets()
    report = evaluate_references(candidates, [strict, lenient])
    for reference, entry in zip((strict, lenient), report["references"], strict=True):
        single = evaluate_dataset(candidates, reference.records)
        expected_aggregate = {
            key: value for key, value in entry["aggregate"].items() if key != "accepted_rate"
        }
        assert single["aggregate"] == expected_aggregate
        assert entry["accepted"] == single["accepted"]
        assert [row["video_id"] for row in entry["records"]] == ["a", "b"]


def test_evaluate_references_marks_ties_without_picking_an_arbitrary_winner():
    candidates, strict, _ = _sets()
    other = ReferenceSet("same", strict.records)
    report = evaluate_references(candidates, [strict, other])
    for metric in ("global_caption_f1", "hallucination", "accepted_rate"):
        cell = report["comparison"][metric]
        assert cell["winner"] is None
        assert cell["best_references"] == ["strict", "same"]


def test_evaluate_references_rejects_duplicate_names_and_mismatched_video_sets():
    candidates, strict, _ = _sets()
    with pytest.raises(ValueError, match="unique"):
        evaluate_references(candidates, [strict, ReferenceSet("strict", strict.records)])
    with pytest.raises(ValueError, match="video_id"):
        evaluate_references(
            candidates,
            [strict, ReferenceSet("subset", (strict.records[0],))],
        )
    with pytest.raises(ValueError, match="at least one"):
        evaluate_references(candidates, [])


def test_evaluate_references_rejects_unsafe_reference_names():
    with pytest.raises(ValueError, match="plain name"):
        ReferenceSet("../escape", ())


def test_cli_eval_single_reference_keeps_the_existing_report_format(tmp_path):
    candidates, strict, _ = _sets()
    candidate_path = tmp_path / "annotations.jsonl"
    reference_path = tmp_path / "references.jsonl"
    atomic_write_jsonl(candidate_path, candidates)
    atomic_write_jsonl(reference_path, strict.records)
    output = tmp_path / "report.json"

    assert main(["eval", str(candidate_path), str(reference_path), "--output", str(output)]) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == "videocap-eval/v0.1"
    assert report["videos"] == 2


def test_cli_eval_multiple_references_writes_the_multi_reference_report(tmp_path):
    candidates, strict, lenient = _sets()
    candidate_path = tmp_path / "annotations.jsonl"
    atomic_write_jsonl(candidate_path, candidates)
    strict_path = tmp_path / "strict.jsonl"
    lenient_path = tmp_path / "warm=lenient.jsonl"
    atomic_write_jsonl(strict_path, strict.records)
    atomic_write_jsonl(lenient_path, lenient.records)
    output = tmp_path / "report.json"

    assert (
        main(
            [
                "eval",
                str(candidate_path),
                str(strict_path),
                f"warm={lenient_path}",
                "--output",
                str(output),
            ]
        )
        == 0
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == "videocap-eval/v0.2"
    assert [entry["name"] for entry in report["references"]] == ["strict", "warm"]
    assert len(report["comparison"]["hallucination"]["values"]) == 2
    assert set(report["per_video"][0]) == {"video_id", "references"}


def test_multi_reference_report_does_not_depend_on_reference_order(tmp_path):
    candidates, strict, lenient = _sets()
    first = evaluate_references(candidates, [strict, lenient])
    second = evaluate_references(candidates, [lenient, strict])
    assert first["references"][0]["name"] == "strict"
    assert second["references"][1]["name"] == "strict"
    assert first["per_video"] == second["per_video"]
    assert (
        first["comparison"]["accepted_rate"]["winner"]
        == (second["comparison"]["accepted_rate"]["winner"])
    )


def test_existing_report_schemas_are_loadable():
    assert load_schema()["properties"]["schema_version"]["const"] == "videocap/v0.2"
    assert load_qa_schema()["properties"]["schema_version"]["const"] == "videocap-qa/v0.1"
    assert MULTI_SCHEMA["properties"]["schema_version"]["const"] == "videocap-eval/v0.2"
    single = json.loads(
        files("videocap.schemas").joinpath("videocap-eval.schema.json").read_text(encoding="utf-8")
    )
    assert "records" in single["required"]
