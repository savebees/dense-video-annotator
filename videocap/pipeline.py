"""The fixed VideoCap annotation pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM, uniform_timestamps
from videocap.config import PipelineConfig
from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.schema import validate_record
from videocap.structured import ProcessingWindow, VideoSample


def processing_windows(
    duration_ms: int,
    config: PipelineConfig,
) -> tuple[ProcessingWindow, ...]:
    """Split a video into overlapping half-open processing windows."""

    step_ms = config.window_ms - config.overlap_ms
    windows: list[ProcessingWindow] = []
    start_ms = 0
    while start_ms < duration_ms:
        end_ms = min(start_ms + config.window_ms, duration_ms)
        evidence = uniform_timestamps(
            start_ms,
            end_ms - 1,
            config.evidence_frames,
        )
        windows.append(
            ProcessingWindow(
                window_id=f"W{len(windows) + 1:04d}",
                start_ms=start_ms,
                end_ms=end_ms,
                evidence_frames_ms=evidence,
            )
        )
        if end_ms == duration_ms:
            break
        start_ms += step_ms
    return tuple(windows)


class PipelineStageError(RuntimeError):
    """A pipeline stage failed; ``stage`` names the stage that raised."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


class VideoCap:
    version = "0.2.0"

    def __init__(self, vlm: VLM, llm: LLM, config: PipelineConfig) -> None:
        self.vlm = vlm
        self.llm = llm
        self.config = config
        # Optional observer called as (stage_id, details) before each stage starts.
        self.progress_hook: Callable[[str, Mapping[str, Any]], None] | None = None
        # Cooperative cancellation probe checked between stages, windows, and events.
        self.should_stop: Callable[[], bool] | None = None

    def _stopped(self) -> bool:
        probe = getattr(self, "should_stop", None)
        return bool(probe and probe())

    def _report(self, stage: str, **details: Any) -> None:
        hook = getattr(self, "progress_hook", None)
        if callable(hook):
            hook(stage, details)

    @staticmethod
    @contextmanager
    def _stage(name: str) -> Any:
        try:
            yield
        except PipelineStageError:
            raise
        except Exception as exc:
            raise PipelineStageError(name, exc) from exc

    def process(self, sample: VideoSample, output_dir: Path) -> Mapping[str, Any]:
        """Annotate one video and retain each inspectable stage.

        Frames are cached only for the video currently being processed; the cache is
        released whatever the outcome so long batches keep bounded memory.
        """

        try:
            return self._process(sample, output_dir)
        finally:
            release = getattr(self.vlm, "release_frames", None)
            if callable(release):
                release()

    def _process(self, sample: VideoSample, output_dir: Path) -> Mapping[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=False)
        with self._stage("planning"):
            if self._stopped():
                raise InterruptedError("cancelled before planning")
            self._report("planning", video_id=sample.video_id)
            windows = processing_windows(sample.duration_ms, self.config)
            atomic_write_jsonl(
                output_dir / "processing_windows.jsonl",
                (window.to_dict() for window in windows),
            )

        with self._stage("window_caption"):
            self._report("window_caption", video_id=sample.video_id, windows=len(windows))
            window_captions_list = []
            for index, window in enumerate(windows):
                if self._stopped():
                    raise InterruptedError("cancelled during window captioning")
                self._report(
                    "window_caption",
                    video_id=sample.video_id,
                    window=window.window_id,
                    done=index,
                    total=len(windows),
                )
                window_captions_list.append(self.vlm.caption_window(sample, window))
            window_captions = tuple(window_captions_list)
            atomic_write_jsonl(
                output_dir / "window_captions.jsonl",
                (caption.to_dict() for caption in window_captions),
            )

        with self._stage("event_proposal"):
            if self._stopped():
                raise InterruptedError("cancelled before event proposal")
            self._report("event_proposal", video_id=sample.video_id, windows=len(windows))
            proposals = self.llm.propose_events(windows, window_captions)
            if not proposals:
                raise ValueError("LLM returned no event proposals")
            atomic_write_jsonl(
                output_dir / "event_proposals.jsonl",
                (proposal.to_dict() for proposal in proposals),
            )

        with self._stage("boundary_review"):
            reviews_list = []
            for index, proposal in enumerate(proposals):
                if self._stopped():
                    raise InterruptedError("cancelled during boundary review")
                self._report(
                    "boundary_review",
                    video_id=sample.video_id,
                    event=proposal.event_id,
                    done=index,
                    total=len(proposals),
                )
                reviews_list.append(self.vlm.review_event_boundary(sample, proposal, windows))
            reviews = tuple(reviews_list)
            self._report(
                "boundary_review",
                video_id=sample.video_id,
                done=len(proposals),
                total=len(proposals),
            )
        rejected = tuple(
            {
                "event_id": proposal.event_id,
                "start_ms": proposal.start_ms,
                "end_ms": proposal.end_ms,
                "short_caption": proposal.short_caption,
                "source_window_ids": list(proposal.source_window_ids),
                "reason": "inconsistent",
            }
            for proposal, review in zip(proposals, reviews, strict=True)
            if review is None
        )
        events = tuple(review for review in reviews if review is not None)
        atomic_write_jsonl(output_dir / "rejected_events.jsonl", rejected)
        with self._stage("boundary_review"):
            if not events:
                raise ValueError("no event proposals survived visual boundary review")
            if any(event.end_ms >= sample.duration_ms for event in events):
                raise ValueError("event boundary falls outside the video")
            atomic_write_jsonl(
                output_dir / "event_boundaries.jsonl",
                (event.to_dict() for event in events),
            )

        with self._stage("event_caption"):
            captions_list = []
            for index, event in enumerate(events):
                if self._stopped():
                    raise InterruptedError("cancelled during event captioning")
                self._report(
                    "event_caption",
                    video_id=sample.video_id,
                    event=event.event_id,
                    done=index,
                    total=len(events),
                )
                captions_list.append(self.vlm.caption_event(sample, event))
            event_captions = tuple(captions_list)
            self._report(
                "event_caption", video_id=sample.video_id, done=len(events), total=len(events)
            )
            atomic_write_jsonl(
                output_dir / "event_captions.jsonl",
                (caption.to_dict() for caption in event_captions),
            )

        with self._stage("global_caption"):
            if self._stopped():
                raise InterruptedError("cancelled before global caption")
            self._report("global_caption", video_id=sample.video_id)
            global_captions = self.llm.merge_global_caption(
                windows,
                window_captions,
                event_captions,
            )
            atomic_write_json(
                output_dir / "global_caption.json",
                {"captions": dict(global_captions)},
            )

        record = {
            "schema_version": "videocap/v0.2",
            "video_id": sample.video_id,
            "duration_ms": sample.duration_ms,
            "captions": dict(global_captions),
            "events": [
                {
                    "event_id": caption.event.event_id,
                    "start_ms": caption.event.start_ms,
                    "end_ms": caption.event.end_ms,
                    "caption": caption.caption,
                    "evidence_frames_ms": list(caption.event.evidence_frames_ms),
                }
                for caption in event_captions
            ],
        }
        split = sample.metadata.get("split")
        if isinstance(split, str) and split.strip():
            record["split"] = split.strip()
        validate_record(record)
        return record


__all__ = ["PipelineStageError", "VideoCap", "processing_windows"]
