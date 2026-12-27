"""Event-grounded video captioning with OpenAI-compatible models."""

from videocap.api import RunHandle, generate_qa, run_eval, run_pipeline, run_status
from videocap.config import Config, ModelConfig, PipelineConfig, VLMConfig
from videocap.eval import ReferenceSet
from videocap.pipeline import VideoCap
from videocap.structured import (
    DIMENSIONS,
    EventCaption,
    EventProposal,
    EventWindow,
    ProcessingWindow,
    VideoSample,
    WindowCaption,
)

__version__ = "0.2.0"

__all__ = [
    "Config",
    "DIMENSIONS",
    "ReferenceSet",
    "RunHandle",
    "generate_qa",
    "run_eval",
    "run_pipeline",
    "run_status",
    "EventCaption",
    "EventProposal",
    "EventWindow",
    "ModelConfig",
    "PipelineConfig",
    "ProcessingWindow",
    "VLMConfig",
    "VideoCap",
    "VideoSample",
    "WindowCaption",
    "__version__",
]
