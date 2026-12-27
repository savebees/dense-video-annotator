from pathlib import Path
from types import SimpleNamespace

import pytest

from videocap.adapters.vlm import (
    VLM,
    InconsistentBoundary,
    coarse_boundary_frames,
    fine_boundary_frames,
    parse_boundary,
    uniform_timestamps,
)
from videocap.config import PipelineConfig
from videocap.pipeline import VideoCap
from videocap.structured import EventProposal, ProcessingWindow, VideoSample


def test_uniform_sampling_includes_both_endpoints():
    assert uniform_timestamps(100, 500, 3) == (100, 300, 500)


def test_frame_extraction_stays_before_the_media_endpoint(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=b"jpeg")

    monkeypatch.setattr("videocap.adapters.vlm.subprocess.run", run)
    vlm = VLM.__new__(VLM)
    vlm.frame_height = 460
    vlm._frames = {}
    sample = VideoSample("clip", Path("clip.mp4"), 20_020)

    vlm._image(sample, 20_019)

    assert commands[0][commands[0].index("-ss") + 1] == "19.920"


def test_boundary_sampling_uses_one_fps_coarse_and_dynamic_fine_review():
    window = ProcessingWindow("W0001", 0, 24_000, (0, 23_999))
    event = EventProposal("event_0000", ("W0001",), "A person cooks.", 0, 24_000)
    coarse, starts, ends = coarse_boundary_frames(event, (window,))
    assert len(coarse) == 24
    assert coarse == starts == ends
    assert coarse == (*range(0, 23_000, 1_000), 23_999)

    fine, starts, ends = fine_boundary_frames(event, 5_000, 20_000, coarse)
    assert starts == (
        3_000,
        3_364,
        3_727,
        4_091,
        4_455,
        4_818,
        5_182,
        5_545,
        5_909,
        6_273,
        6_636,
        7_000,
    )
    assert ends == (
        18_000,
        18_364,
        18_727,
        19_091,
        19_455,
        19_818,
        20_182,
        20_545,
        20_909,
        21_273,
        21_636,
        22_000,
    )
    assert len(fine) == 24


def test_coarse_sampling_caps_long_events_and_fine_sampling_keeps_media_edges():
    windows = (
        ProcessingWindow("W0001", 0, 24_000, (0, 23_999)),
        ProcessingWindow("W0002", 22_000, 40_000, (22_000, 39_999)),
    )
    event = EventProposal(
        "event_0000", ("W0001", "W0002"), "A rabbit explores a meadow.", 0, 40_000
    )

    coarse, starts, ends = coarse_boundary_frames(event, windows)
    assert len(coarse) == 24
    assert coarse == starts == ends
    assert coarse[0] == 0
    assert coarse[-1] == 39_999

    fine, starts, ends = fine_boundary_frames(event, 0, 39_999, coarse)
    assert starts[0] == 0
    assert ends[-1] == 39_999
    assert len(fine) <= 24


def test_fine_sampling_expands_with_long_event_coarse_spacing():
    windows = tuple(
        ProcessingWindow(
            f"W{index + 1:04d}",
            index * 22_000,
            min(index * 22_000 + 24_000, 90_000),
            (index * 22_000, min(index * 22_000 + 24_000, 90_000) - 1),
        )
        for index in range(4)
    )
    event = EventProposal(
        "event_0000",
        tuple(window.window_id for window in windows),
        "A person completes one long activity.",
        0,
        90_000,
    )
    coarse, _, _ = coarse_boundary_frames(event, windows)
    coarse_start, coarse_end = coarse[3], coarse[-4]

    fine, starts, ends = fine_boundary_frames(event, coarse_start, coarse_end, coarse)

    local_start_gap = max(coarse_start - coarse[2], coarse[4] - coarse_start)
    local_end_gap = max(coarse_end - coarse[-5], coarse[-3] - coarse_end)
    assert starts[0] == coarse_start - local_start_gap
    assert starts[-1] == coarse_start + local_start_gap
    assert ends[0] == coarse_end - local_end_gap
    assert ends[-1] == coarse_end + local_end_gap
    assert len(starts) == len(ends) == 12
    assert len(fine) == 24


def test_boundary_parser_requires_supplied_frames():
    assert parse_boundary(
        "STATUS: OK\nSTART_MS: 1000\nEND_MS: 3000",
        start_frames=(0, 1_000),
        end_frames=(3_000, 4_000),
        coarse=True,
    ) == (1_000, 3_000)

    with pytest.raises(ValueError, match="supplied frames"):
        parse_boundary(
            "START_MS: 1500\nEND_MS: 3000",
            start_frames=(0, 1_000),
            end_frames=(3_000, 4_000),
            coarse=False,
        )


def test_boundary_parser_exposes_inconsistent_as_a_distinct_outcome():
    with pytest.raises(InconsistentBoundary):
        parse_boundary(
            "STATUS: INCONSISTENT\nSTART_MS: NONE\nEND_MS: NONE",
            start_frames=(0, 1_000),
            end_frames=(3_000, 4_000),
            coarse=True,
        )


class InconsistentChat:
    def complete_parsed(self, messages, *, max_tokens, parse):
        return parse("STATUS: INCONSISTENT\nSTART_MS: NONE\nEND_MS: NONE")


def test_vlm_boundary_review_returns_none_when_event_is_inconsistent():
    vlm = VLM.__new__(VLM)
    vlm.chat = InconsistentChat()
    vlm.frame_height = 460
    vlm.max_tokens = None
    vlm._frames = {}
    vlm._image = lambda sample, timestamp: "data:image/jpeg;base64,AA=="
    window = ProcessingWindow("W0001", 0, 24_000, (0, 23_999))
    event = EventProposal("event_0000", ("W0001",), "A person cooks.", 0, 24_000)
    sample = VideoSample("clip", Path("clip.mp4"), 24_000)

    assert vlm.review_event_boundary(sample, event, (window,)) is None


def test_frame_cache_is_scoped_to_the_current_video_and_released(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=b"jpeg")

    monkeypatch.setattr("videocap.adapters.vlm.subprocess.run", run)
    vlm = VLM.__new__(VLM)
    vlm.frame_height = 460
    vlm._frames = {}
    first = VideoSample("one", Path("one.mp4"), 4_000)
    second = VideoSample("two", Path("two.mp4"), 4_000)

    assert vlm._image(first, 0).startswith("data:image/jpeg;base64,")
    vlm._image(first, 0)  # served from cache
    assert len(commands) == 1
    vlm._image(second, 0)  # switching videos drops the first video's frame
    assert len(vlm._frames) == 1 and next(iter(vlm._frames))[0] == str(second.video_path)
    assert len(commands) == 2

    vlm.release_frames()
    assert vlm._frames == {}
    vlm._image(second, 0)
    assert len(commands) == 3  # released frames are re-extracted if needed


def test_pipeline_releases_cached_frames_after_success_and_failure(tmp_path):
    class TrackingVLM:
        def __init__(self, fail=False):
            self.fail = fail
            self.released = 0

        def caption_window(self, sample, window):
            if self.fail:
                raise RuntimeError("boom")
            from videocap.structured import DIMENSIONS, WindowCaption

            return WindowCaption(
                window.window_id, {d: "x" for d in DIMENSIONS}, window.evidence_frames_ms
            )

        def review_event_boundary(self, sample, proposal, windows):
            from videocap.structured import EventWindow

            return EventWindow(
                proposal.event_id,
                proposal.start_ms,
                proposal.end_ms - 1,
                (proposal.start_ms, proposal.end_ms - 1),
            )

        def caption_event(self, sample, event):
            from videocap.structured import EventCaption

            return EventCaption(event, "caption", event.evidence_frames_ms)

        def release_frames(self):
            self.released += 1

    class LLMStub:
        def propose_events(self, windows, captions):
            from videocap.structured import EventProposal

            return (
                EventProposal("event_0000", (windows[0].window_id,), "short", 0, windows[0].end_ms),
            )

        def merge_global_caption(self, windows, captions, events):
            from videocap.structured import DIMENSIONS

            return {d: "x" for d in DIMENSIONS}

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    sample = VideoSample("clip", video, 2_000)
    config = PipelineConfig(window_ms=2_000, overlap_ms=0, evidence_frames=2)
    pipeline = VideoCap(TrackingVLM(), LLMStub(), config)
    pipeline.process(sample, tmp_path / "ok")
    assert pipeline.vlm.released == 1

    failing = VideoCap(TrackingVLM(fail=True), LLMStub(), config)
    from videocap.pipeline import PipelineStageError

    with pytest.raises(PipelineStageError):
        failing.process(sample, tmp_path / "bad")
    assert failing.vlm.released == 1
