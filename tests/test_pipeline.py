import json

import pytest

from videocap.config import PipelineConfig
from videocap.pipeline import PipelineStageError, VideoCap, processing_windows
from videocap.structured import (
    DIMENSIONS,
    EventCaption,
    EventProposal,
    EventWindow,
    VideoSample,
    WindowCaption,
)


class FakeVLM:
    def caption_window(self, sample, window):
        return WindowCaption(
            window.window_id,
            {name: f"{name} for {window.window_id}" for name in DIMENSIONS},
            window.evidence_frames_ms,
        )

    def review_event_boundary(self, sample, proposal, windows):
        return EventWindow(
            proposal.event_id,
            proposal.start_ms,
            proposal.end_ms - 1,
            (proposal.start_ms, proposal.end_ms - 1),
        )

    def caption_event(self, sample, event):
        return EventCaption(event, "A complete event caption.", (event.start_ms, event.end_ms))


class FakeLLM:
    def propose_events(self, windows, captions):
        return (
            EventProposal(
                "event_0000",
                tuple(window.window_id for window in windows),
                "One coherent activity.",
                windows[0].start_ms,
                windows[-1].end_ms,
            ),
        )

    def merge_global_caption(self, windows, window_captions, events):
        return {name: f"Global {name}." for name in DIMENSIONS}


def test_processing_windows_use_the_public_default_profile():
    windows = processing_windows(60_000, PipelineConfig())
    assert [(window.start_ms, window.end_ms) for window in windows] == [
        (0, 24_000),
        (22_000, 46_000),
        (44_000, 60_000),
    ]
    assert all(len(window.evidence_frames_ms) == 8 for window in windows)
    assert windows[-1].evidence_frames_ms[-1] == 59_999


def test_pipeline_writes_only_real_annotation_stages(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fixture")
    sample = VideoSample("demo", video, 4_000)
    pipeline = VideoCap(
        FakeVLM(),
        FakeLLM(),
        PipelineConfig(window_ms=4_000, overlap_ms=0, evidence_frames=3),
    )

    record = pipeline.process(sample, tmp_path / "stages")

    assert record["schema_version"] == "videocap/v0.2"
    assert record["events"][0]["caption"] == "A complete event caption."
    assert list(record["events"][0]) == [
        "event_id",
        "start_ms",
        "end_ms",
        "caption",
        "evidence_frames_ms",
    ]
    event_caption = json.loads(
        (tmp_path / "stages/event_captions.jsonl").read_text(encoding="utf-8")
    )
    assert list(event_caption) == [
        "event_id",
        "start_ms",
        "end_ms",
        "caption",
        "evidence_frames_ms",
        "caption_frames_ms",
    ]
    assert {path.name for path in (tmp_path / "stages").iterdir()} == {
        "processing_windows.jsonl",
        "window_captions.jsonl",
        "event_proposals.jsonl",
        "event_boundaries.jsonl",
        "event_captions.jsonl",
        "global_caption.json",
        "rejected_events.jsonl",
    }


class MultiEventLLM(FakeLLM):
    def propose_events(self, windows, captions):
        return tuple(
            EventProposal(
                f"event_{index:04d}",
                (window.window_id,),
                f"Activity {index}.",
                window.start_ms,
                window.end_ms,
            )
            for index, window in enumerate(windows[:2])
        )


class RejectingVLM(FakeVLM):
    def __init__(self, rejected_event_ids):
        self.rejected_event_ids = set(rejected_event_ids)

    def review_event_boundary(self, sample, proposal, windows):
        if proposal.event_id in self.rejected_event_ids:
            return None
        return super().review_event_boundary(sample, proposal, windows)


def _two_window_pipeline(tmp_path, rejected_event_ids):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fixture")
    sample = VideoSample("demo", video, 8_000)
    pipeline = VideoCap(
        RejectingVLM(rejected_event_ids),
        MultiEventLLM(),
        PipelineConfig(window_ms=4_000, overlap_ms=0, evidence_frames=3),
    )
    return pipeline, sample


def test_rejected_event_is_recorded_without_failing_the_video(tmp_path):
    pipeline, sample = _two_window_pipeline(tmp_path, {"event_0000"})

    record = pipeline.process(sample, tmp_path / "stages")

    assert [event["event_id"] for event in record["events"]] == ["event_0001"]
    rejected = [
        json.loads(line)
        for line in (
            (tmp_path / "stages/rejected_events.jsonl").read_text(encoding="utf-8").splitlines()
        )
    ]
    assert rejected == [
        {
            "event_id": "event_0000",
            "start_ms": 0,
            "end_ms": 4_000,
            "short_caption": "Activity 0.",
            "source_window_ids": ["W0001"],
            "reason": "inconsistent",
        }
    ]


def test_pipeline_fails_only_when_every_event_is_rejected(tmp_path):
    pipeline, sample = _two_window_pipeline(tmp_path, {"event_0000", "event_0001"})

    with pytest.raises(PipelineStageError, match="survived visual boundary review") as info:
        pipeline.process(sample, tmp_path / "stages")
    assert info.value.stage == "boundary_review"

    rejected = (tmp_path / "stages/rejected_events.jsonl").read_text(encoding="utf-8")
    assert len(rejected.splitlines()) == 2
