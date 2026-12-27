import json

import pytest

from videocap.cli import main
from videocap.eval import ReferenceSet, evaluate_dataset, evaluate_references
from videocap.qa_runner import run_qa
from videocap.schema import validate_qa_record, validate_record


def _annotation(video_id, split=None):
    record = {
        "schema_version": "videocap/v0.2",
        "video_id": video_id,
        "duration_ms": 1_000,
        "captions": {
            name: "The rabbit hops."
            for name in ("short", "main_object", "background", "camera", "detailed")
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": 1_000,
                "evidence_frames_ms": [0, 999],
                "caption": "The rabbit hops.",
            }
        ],
    }
    if split is not None:
        record["split"] = split
    return record


def test_annotation_split_field_is_optional_and_record_stays_valid(tmp_path):
    validate_record(_annotation("a"))
    validate_record(_annotation("a", "train"))
    source = tmp_path / "annotations.jsonl"
    source.write_text(
        json.dumps(_annotation("a", "train")) + "\n" + json.dumps(_annotation("b", "train")) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "qa.jsonl"

    assert (
        main(["qa", str(source), "--output", str(output), "--output-root", str(tmp_path / "runs")])
        == 0
    )
    docs = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [doc["split"] for doc in docs] == ["train", "train"]
    for doc in docs:
        validate_qa_record(doc)


def test_qa_explicit_split_overrides_annotation_split(tmp_path):
    source = tmp_path / "annotations.jsonl"
    source.write_text(json.dumps(_annotation("a", "train")) + "\n", encoding="utf-8")
    output = tmp_path / "qa.jsonl"

    assert (
        main(
            [
                "qa",
                str(source),
                "--output",
                str(output),
                "--split",
                "dev",
                "--output-root",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["split"] == "dev"


def test_qa_rejects_mixed_annotation_splits_when_none_requested(tmp_path):
    source = tmp_path / "annotations.jsonl"
    source.write_text(
        json.dumps(_annotation("a", "train")) + "\n" + json.dumps(_annotation("b", "test")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mixes splits"):
        run_qa(
            [json.loads(line) for line in source.read_text().splitlines()],
            output=tmp_path / "qa.jsonl",
            output_root=tmp_path / "runs",
        )
    # An explicit split disambiguates the mixed input.
    result = run_qa(
        [json.loads(line) for line in source.read_text().splitlines()],
        output=tmp_path / "qa.jsonl",
        output_root=tmp_path / "runs",
        split="all",
    )
    docs = [json.loads(line) for line in result.annotations.read_text().splitlines()]
    assert [doc["split"] for doc in docs] == ["all", "all"]


def test_eval_uses_the_records_split_when_not_specified(tmp_path):
    train = _annotation("a", "train")
    test = _annotation("b", "test")
    assert evaluate_dataset([train], [train])["split"] == "train"
    # Mixed or missing labels keep the old fallback.
    assert (
        evaluate_dataset([train, dict(test, video_id="c")], [train, dict(test, video_id="c")])[
            "split"
        ]
        == "unspecified"
    )
    report = evaluate_references(
        [train],
        [ReferenceSet("ref", (train,)), ReferenceSet("other", (dict(train),))],
    )
    assert report["split"] == "train"
    explicit = evaluate_dataset([train], [train], split="custom")
    assert explicit["split"] == "custom"


def test_cli_eval_uses_record_split_by_default(tmp_path):
    record = _annotation("a", "dev")
    candidates = tmp_path / "candidates.jsonl"
    references = tmp_path / "references.jsonl"
    candidates.write_text(json.dumps(record) + "\n")
    references.write_text(json.dumps(record) + "\n")
    output = tmp_path / "report.json"

    assert main(["eval", str(candidates), str(references), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["split"] == "dev"


def test_pipeline_carries_manifest_split_into_annotation_record(tmp_path):
    from videocap.config import PipelineConfig
    from videocap.pipeline import VideoCap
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
    pipeline = VideoCap(
        VLM(), LLM(), PipelineConfig(window_ms=2_000, overlap_ms=0, evidence_frames=2)
    )
    tagged = pipeline.process(
        VideoSample("a", video, 2_000, metadata={"split": "train"}), tmp_path / "one"
    )
    assert tagged["split"] == "train"
    plain = pipeline.process(VideoSample("b", video, 2_000), tmp_path / "two")
    assert "split" not in plain
