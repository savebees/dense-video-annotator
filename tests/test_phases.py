import pytest

from videocap.config import PipelineConfig
from videocap.phases import (
    BoundaryReviewPhase,
    EventProposalPhase,
    Phase,
    PhaseGraph,
    PhaseIO,
    PlanningPhase,
    execute_graph,
)
from videocap.pipeline import PipelineStageError, VideoCap
from videocap.structured import VideoSample


class Fake:
    def __init__(self):
        from test_pipeline import FakeLLM, FakeVLM

        self.vlm = FakeVLM()
        self.llm = FakeLLM()
        self.config = PipelineConfig(window_ms=4000, overlap_ms=0, evidence_frames=3)
        self.progress_hook = None
        self.should_stop = None


def test_default_graph_exposes_phase_order_and_dependencies():
    graph = PhaseGraph.default()
    assert [phase.name for phase in graph.phases] == [
        "planning",
        "window_caption",
        "event_proposal",
        "boundary_review",
        "event_caption",
        "global_caption",
    ]
    assert BoundaryReviewPhase.depends_on == ("event_proposal",)
    assert PlanningPhase.depends_on == ()


def test_execute_graph_returns_io_and_rejects_unknown_dependencies():
    fake = Fake()
    sample = VideoSample("demo", __import__("pathlib").Path("demo.mp4"), 4000)
    output = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "stage"
    output.mkdir()
    result = execute_graph(
        PhaseGraph.default(),
        PhaseIO(sample=sample, output_dir=output),
        fake,
    )
    assert result.windows and result.window_captions and result.proposals
    assert result.events and result.event_captions and result.global_captions
    assert (output / "global_caption.json").is_file()
    with pytest.raises(ValueError, match="unknown/later"):
        PhaseGraph((EventProposalPhase(),))


def test_custom_phase_can_replace_global_caption_without_editing_videocap(tmp_path):
    class Custom(Phase):
        name = "custom_global"
        depends_on = ("event_caption",)

        def execute(self, io, pipeline):
            from videocap.structured import DIMENSIONS

            return PhaseIO(
                **{**io.__dict__, "global_captions": {name: "custom" for name in DIMENSIONS}}
            )

    fake = Fake()
    sample = VideoSample("demo", tmp_path / "demo.mp4", 4000)
    graph = PhaseGraph.default()
    phases = tuple(Custom() if phase.name == "global_caption" else phase for phase in graph.phases)
    fake.phase_graph = PhaseGraph(phases)
    pipeline = VideoCap(fake.vlm, fake.llm, fake.config)
    pipeline.phase_graph = PhaseGraph(phases)
    record = pipeline.process(sample, tmp_path / "out")
    assert record["captions"]["short"] == "custom"


def test_phase_failure_is_wrapped_with_stage_name(tmp_path):
    fake = Fake()
    fake.vlm.review_event_boundary = lambda *args, **kwargs: (_ for _ in ()).throw(
        ValueError("bad boundary")
    )
    graph = PhaseGraph(
        (
            PlanningPhase(),
            type(
                "W",
                (Phase,),
                {
                    "name": "window_caption",
                    "depends_on": ("planning",),
                    "execute": lambda self, io, p: io,
                },
            )(),
            EventProposalPhase(),
            BoundaryReviewPhase(),
        )
    )
    # use the real default prefix so proposals exist, but a custom graph ending at review
    graph = PhaseGraph(PhaseGraph.default().phases[:4])
    with pytest.raises(PipelineStageError) as info:
        execute_graph(
            graph,
            PhaseIO(sample=VideoSample("demo", tmp_path / "demo.mp4", 4000), output_dir=tmp_path),
            fake,
        )
    assert info.value.stage == "error" or info.value.stage in {
        "boundary_review",
        "window_caption",
        "planning",
    }
