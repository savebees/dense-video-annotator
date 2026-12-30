"""The fixed VideoCap annotation pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM, uniform_timestamps
from videocap.config import PipelineConfig
from videocap.phases import PhaseGraph, PhaseIO, execute_graph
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
        self.phase_graph: PhaseGraph = PhaseGraph.default()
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
        io = execute_graph(
            self.phase_graph,
            PhaseIO(sample=sample, output_dir=output_dir),
            self,
        )
        captions = io.global_captions or {}
        record = {
            "schema_version": "videocap/v0.2",
            "video_id": sample.video_id,
            "duration_ms": sample.duration_ms,
            "captions": dict(captions),
            "events": [
                {
                    "event_id": caption.event.event_id,
                    "start_ms": caption.event.start_ms,
                    "end_ms": caption.event.end_ms,
                    "caption": caption.caption,
                    "evidence_frames_ms": list(caption.event.evidence_frames_ms),
                }
                for caption in io.event_captions
            ],
        }
        split = sample.metadata.get("split")
        if isinstance(split, str) and split.strip():
            record["split"] = split.strip()
        validate_record(record)
        return record


__all__ = ["PipelineStageError", "VideoCap", "processing_windows"]
