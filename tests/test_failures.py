import json

import pytest

from videocap.config import Config, PipelineConfig
from videocap.pipeline import PipelineStageError, VideoCap
from videocap.runner import run, summarize_failures
from videocap.structured import VideoSample


def _sample(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    return VideoSample("clip", video, 1_000)


class GoodVLM:
    def caption_window(self, sample, window):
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


class GoodLLM:
    def propose_events(self, windows, captions):
        from videocap.structured import EventProposal

        return (
            EventProposal(
                "event_0000",
                (windows[0].window_id,),
                "short",
                windows[0].start_ms,
                windows[0].end_ms,
            ),
        )

    def merge_global_caption(self, windows, captions, events):
        from videocap.structured import DIMENSIONS

        return {d: "x" for d in DIMENSIONS}


class BoomVLM(GoodVLM):
    def __init__(self, stage):
        self.stage = stage

    def caption_window(self, sample, window):
        if self.stage == "caption_window":
            raise TimeoutError("vlm timed out")
        return super().caption_window(sample, window)

    def review_event_boundary(self, sample, proposal, windows):
        if self.stage == "review_event_boundary":
            raise ValueError("bad boundary response")
        return super().review_event_boundary(sample, proposal, windows)

    def caption_event(self, sample, event):
        if self.stage == "caption_event":
            raise RuntimeError("caption failed")
        return super().caption_event(sample, event)


class BoomLLM(GoodLLM):
    def __init__(self, stage):
        self.stage = stage

    def propose_events(self, windows, captions):
        if self.stage == "propose_events":
            raise ValueError("no event output")
        return super().propose_events(windows, captions)

    def merge_global_caption(self, windows, captions, events):
        if self.stage == "merge_global_caption":
            raise RuntimeError("global failed")
        return super().merge_global_caption(windows, captions, events)


@pytest.mark.parametrize(
    ("vlm_stage", "llm_stage", "expected_stage", "expected_error"),
    [
        ("caption_window", None, "window_caption", "TimeoutError"),
        (None, "propose_events", "event_proposal", "ValueError"),
        ("review_event_boundary", None, "boundary_review", "ValueError"),
        ("caption_event", None, "event_caption", "RuntimeError"),
        (None, "merge_global_caption", "global_caption", "RuntimeError"),
    ],
)
def test_pipeline_attributes_failures_to_the_stage_that_raised(
    tmp_path, vlm_stage, llm_stage, expected_stage, expected_error
):
    pipeline = VideoCap(
        BoomVLM(vlm_stage) if vlm_stage else GoodVLM(),
        BoomLLM(llm_stage) if llm_stage else GoodLLM(),
        PipelineConfig(window_ms=1_000, overlap_ms=0, evidence_frames=2),
    )
    with pytest.raises(PipelineStageError) as info:
        pipeline.process(_sample(tmp_path), tmp_path / "stages")
    assert info.value.stage == expected_stage
    assert type(info.value.cause).__name__ == expected_error


def test_runner_records_stage_and_summary_for_failed_videos(tmp_path):
    class StagePipeline:
        version = "test"

        def process(self, sample, output_dir):
            output_dir.mkdir(parents=True)
            if sample.video_id == "b":
                raise PipelineStageError("boundary_review", ValueError("inconsistent"))
            if sample.video_id == "c":
                raise RuntimeError("raw failure")
            return {"video_id": sample.video_id}

    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.mp4").write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"video_id": n, "video_path": f"{n}.mp4", "duration_ms": 1000})
            for n in ("a", "b", "c")
        )
        + "\n",
        encoding="utf-8",
    )
    config = Config.from_dict(
        {
            "vlm": {"base_url": "https://v.example/v1", "api_key_env": "V_KEY", "model": "v"},
            "llm": {"base_url": "https://l.example/v1", "api_key_env": "L_KEY", "model": "l"},
        }
    )
    samples = tuple(VideoSample(n, tmp_path / f"{n}.mp4", 1000) for n in ("a", "b", "c"))

    result = run(StagePipeline(), samples, config, manifest, tmp_path / "runs", run_id="stages")

    failures = [
        json.loads(line) for line in (result.run_dir / "failures.jsonl").read_text().splitlines()
    ]
    assert failures == [
        {
            "video_id": "b",
            "stage": "boundary_review",
            "error_type": "ValueError",
            "message": "inconsistent",
        },
        {
            "video_id": "c",
            "stage": "unknown",
            "error_type": "RuntimeError",
            "message": "raw failure",
        },
    ]
    assert result.summary["failed"] == 2
    assert result.summary["failures"] == {
        "by_stage": {"boundary_review": 1, "unknown": 1},
        "by_error_type": {"RuntimeError": 1, "ValueError": 1},
    }


def test_summarize_failures_counts_unknown_stages():
    summary = summarize_failures(
        [
            {"stage": "boundary_review", "error_type": "ValueError"},
            {"stage": "boundary_review", "error_type": "ValueError"},
            {"error_type": "TimeoutError"},
        ]
    )
    assert summary == {
        "by_stage": {"boundary_review": 2, "unknown": 1},
        "by_error_type": {"TimeoutError": 1, "ValueError": 2},
    }
    assert summarize_failures([]) == {"by_stage": {}, "by_error_type": {}}
