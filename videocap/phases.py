"""Composable annotation phases and a small checkpoint-aware graph executor.

The public ``VideoCap`` facade keeps the legacy call signatures and artifact paths.  This
module makes the sequence explicit as a DAG so experiments (alternate captions, parallel or
reordered boundary review) can plug in at the phase level without editing the central
pipeline loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.structured import (
    EventCaption,
    EventProposal,
    EventWindow,
    ProcessingWindow,
    VideoSample,
    WindowCaption,
)


@dataclass(frozen=True)
class PhaseIO:
    """Mutable in-memory artefacts flowing between phases of one video."""

    sample: VideoSample
    output_dir: Path
    windows: tuple[ProcessingWindow, ...] = ()
    window_captions: tuple[WindowCaption, ...] = ()
    proposals: tuple[EventProposal, ...] = ()
    reviews: tuple[EventWindow | None, ...] = ()
    events: tuple[EventWindow, ...] = ()
    event_captions: tuple[EventCaption, ...] = ()
    global_captions: Mapping[str, str] | None = None


class Phase:
    """One named, interruptible step with immutable-by-convention declarations."""

    name: str = ""
    depends_on: tuple[str, ...] = ()
    artifact: str | None = None

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:  # pragma: no cover - interface
        raise NotImplementedError

    def _progress(self, pipeline: Any, **details: Any) -> None:
        hook = getattr(pipeline, "progress_hook", None)
        if callable(hook):
            hook(self.name, details)

    def _checkpoint(self, io: PhaseIO, path: str, records: Any) -> None:
        atomic_write_jsonl(io.output_dir / path, records)

    def _check(self, pipeline: Any, message: str) -> None:
        probe = getattr(pipeline, "should_stop", None)
        if callable(probe) and probe():
            raise InterruptedError(message)


class PlanningPhase(Phase):
    name = "planning"
    artifact = "processing_windows.jsonl"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        from videocap.pipeline import processing_windows

        self._check(pipeline, "cancelled before planning")
        self._progress(pipeline, video_id=io.sample.video_id)
        windows = processing_windows(io.sample.duration_ms, pipeline.config)
        self._checkpoint(io, self.artifact, (window.to_dict() for window in windows))
        return PhaseIO(**{**io.__dict__, "windows": windows})


class WindowCaptionPhase(Phase):
    name = "window_caption"
    depends_on = ("planning",)
    artifact = "window_captions.jsonl"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        captions = []
        self._progress(pipeline, video_id=io.sample.video_id, windows=len(io.windows))
        for index, window in enumerate(io.windows):
            self._check(pipeline, "cancelled during window captioning")
            self._progress(
                pipeline,
                video_id=io.sample.video_id,
                window=window.window_id,
                done=index,
                total=len(io.windows),
            )
            captions.append(pipeline.vlm.caption_window(io.sample, window))
        result = tuple(captions)
        self._checkpoint(io, self.artifact, (caption.to_dict() for caption in result))
        return PhaseIO(**{**io.__dict__, "window_captions": result})


class EventProposalPhase(Phase):
    name = "event_proposal"
    depends_on = ("window_caption",)
    artifact = "event_proposals.jsonl"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        self._check(pipeline, "cancelled before event proposal")
        self._progress(pipeline, video_id=io.sample.video_id, windows=len(io.windows))
        proposals = tuple(pipeline.llm.propose_events(io.windows, io.window_captions))
        if not proposals:
            raise ValueError("LLM returned no event proposals")
        self._checkpoint(io, self.artifact, (proposal.to_dict() for proposal in proposals))
        return PhaseIO(**{**io.__dict__, "proposals": proposals})


class BoundaryReviewPhase(Phase):
    name = "boundary_review"
    depends_on = ("event_proposal",)
    artifact = "event_boundaries.jsonl"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        reviews_list: list[EventWindow | None] = []
        for index, proposal in enumerate(io.proposals):
            self._check(pipeline, "cancelled during boundary review")
            self._progress(
                pipeline,
                video_id=io.sample.video_id,
                event=proposal.event_id,
                done=index,
                total=len(io.proposals),
            )
            reviews_list.append(pipeline.vlm.review_event_boundary(io.sample, proposal, io.windows))
        reviews = tuple(reviews_list)
        self._progress(
            pipeline,
            video_id=io.sample.video_id,
            done=len(io.proposals),
            total=len(io.proposals),
        )
        rejected = (
            {
                "event_id": proposal.event_id,
                "start_ms": proposal.start_ms,
                "end_ms": proposal.end_ms,
                "short_caption": proposal.short_caption,
                "source_window_ids": list(proposal.source_window_ids),
                "reason": "inconsistent",
            }
            for proposal, review in zip(io.proposals, reviews, strict=True)
            if review is None
        )
        self._checkpoint(io, "rejected_events.jsonl", rejected)
        events = tuple(review for review in reviews if review is not None)
        if not events:
            raise ValueError("no event proposals survived visual boundary review")
        if any(event.end_ms >= io.sample.duration_ms for event in events):
            raise ValueError("event boundary falls outside the video")
        self._checkpoint(io, self.artifact, (event.to_dict() for event in events))
        return PhaseIO(**{**io.__dict__, "reviews": reviews, "events": events})


class EventCaptionPhase(Phase):
    name = "event_caption"
    depends_on = ("boundary_review",)
    artifact = "event_captions.jsonl"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        captions_list = []
        for index, event in enumerate(io.events):
            self._check(pipeline, "cancelled during event captioning")
            self._progress(
                pipeline,
                video_id=io.sample.video_id,
                event=event.event_id,
                done=index,
                total=len(io.events),
            )
            captions_list.append(pipeline.vlm.caption_event(io.sample, event))
        captions = tuple(captions_list)
        self._progress(
            pipeline,
            video_id=io.sample.video_id,
            done=len(io.events),
            total=len(io.events),
        )
        self._checkpoint(io, self.artifact, (caption.to_dict() for caption in captions))
        return PhaseIO(**{**io.__dict__, "event_captions": captions})


class GlobalCaptionPhase(Phase):
    name = "global_caption"
    depends_on = ("event_caption",)
    artifact = "global_caption.json"

    def execute(self, io: PhaseIO, pipeline: Any) -> PhaseIO:
        self._check(pipeline, "cancelled before global caption")
        self._progress(pipeline, video_id=io.sample.video_id)
        captions = pipeline.llm.merge_global_caption(
            io.windows, io.window_captions, io.event_captions
        )
        atomic_write_json(io.output_dir / self.artifact, {"captions": dict(captions)})
        return PhaseIO(**{**io.__dict__, "global_captions": captions})


@dataclass
class PhaseGraph:
    phases: tuple[Phase, ...]

    def __post_init__(self) -> None:
        names = [phase.name for phase in self.phases]
        if len(names) != len(set(names)):
            raise ValueError("phase names must be unique")
        known: set[str] = set()
        for phase in self.phases:
            missing = set(phase.depends_on) - known
            if missing:
                raise ValueError(
                    f"phase {phase.name} depends on unknown/later phases {sorted(missing)}"
                )
            known.add(phase.name)

    @classmethod
    def default(cls) -> PhaseGraph:
        return cls(
            (
                PlanningPhase(),
                WindowCaptionPhase(),
                EventProposalPhase(),
                BoundaryReviewPhase(),
                EventCaptionPhase(),
                GlobalCaptionPhase(),
            )
        )


def execute_graph(graph: PhaseGraph, io: PhaseIO, pipeline: Any) -> PhaseIO:
    """Run phases in dependency order, wrapping errors with the phase they came from."""

    from videocap.pipeline import PipelineStageError

    for phase in graph.phases:
        try:
            io = phase.execute(io, pipeline)
        except PipelineStageError:
            raise
        except Exception as exc:
            raise PipelineStageError(phase.name, exc) from exc
    return io


__all__ = ["Phase", "PhaseGraph", "PhaseIO", "execute_graph"]
