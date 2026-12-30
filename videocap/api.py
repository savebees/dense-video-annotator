"""Public programmatic API for VideoCap.

The functions here are the stable entry points for code that does not go through
the command line or browser UI: start an annotation run, inspect its state,
generate QA and evaluate against references. They return plain dataclasses,
dicts and paths, and raise the same exceptions as the lower-level modules.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM
from videocap.config import Config
from videocap.dataset import load_manifest
from videocap.eval import (
    DEFAULT_THRESHOLDS,
    ReferenceSet,
    evaluate_dataset,
    evaluate_references,
)
from videocap.pipeline import VideoCap
from videocap.qa_runner import QARunResult, run_qa
from videocap.runner import RunResult, run

__all__ = [
    "RunHandle",
    "generate_qa",
    "run_eval",
    "run_pipeline",
    "run_status",
]


@dataclass(frozen=True)
class RunHandle:
    """A started annotation run, whether finished or still in progress."""

    run_dir: Path
    summary: Mapping[str, Any]

    @property
    def run_id(self) -> str:
        return str(self.summary["run_id"])

    @property
    def finished(self) -> bool:
        return self.summary["succeeded"] + self.summary["failed"] >= self.summary["videos"]

    @property
    def annotations_path(self) -> Path:
        return self.run_dir / "annotations.jsonl"

    @property
    def failures_path(self) -> Path:
        return self.run_dir / "failures.jsonl"

    def annotations(self) -> list[dict[str, Any]]:
        """Completed annotation records in manifest order."""

        return _read_jsonl(self.annotations_path)

    def failures(self) -> list[dict[str, Any]]:
        """Failure records (video_id, stage, error_type, message)."""

        return _read_jsonl(self.failures_path)

    def failures_by_stage(self) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for failure in self.failures():
            grouped.setdefault(str(failure.get("stage", "unknown")), []).append(failure)
        return grouped

    def status(self) -> dict[str, Any]:
        return dict(self.summary)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _as_config(config: Config | str | Path) -> Config:
    return config if isinstance(config, Config) else Config.load(config)


def run_pipeline(
    manifest: str | Path,
    config: Config | str | Path,
    *,
    output_root: str | Path = "runs",
    run_id: str | None = None,
    resume: bool = False,
    split: str | None = None,
    verify_durations: bool = True,
    should_stop: Callable[[], bool] | None = None,
) -> RunHandle:
    """Annotation entry point with the same behaviour as ``videocap run``."""

    cfg = _as_config(config)
    if split and resume:
        raise ValueError("split cannot be combined with resume (config/manifest must match)")
    samples = load_manifest(manifest, verify_durations=verify_durations)
    if split:
        samples = tuple(
            replace(sample, metadata={**sample.metadata, "split": split}) for sample in samples
        )
    pipeline = VideoCap(VLM(cfg.vlm), LLM(cfg.llm), cfg.pipeline)
    result: RunResult = run(
        pipeline,
        samples,
        cfg,
        manifest,
        output_root,
        run_id=run_id,
        resume=resume,
        should_stop=should_stop,
    )
    return RunHandle(result.run_dir, result.summary)


def run_status(run_dir: str | Path) -> RunHandle:
    """Read the summary of an existing run directory without modifying it."""

    path = Path(run_dir).expanduser().resolve()
    summary_path = path / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"not a run directory: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = {
            "run_id": manifest.get("run_id", path.name),
            "videos": manifest.get("dataset", {}).get("videos", 0),
            "succeeded": len(_read_jsonl(path / "annotations.jsonl")),
            "failed": len(_read_jsonl(path / "failures.jsonl")),
            "duration_sec": None,
        }
    return RunHandle(path, summary)


def generate_qa(
    annotations: str | Path | Sequence[Mapping[str, Any]],
    *,
    output: str | Path,
    config: Config | str | Path | None = None,
    report: str | Path | None = None,
    split: str = "unspecified",
    include_choices: bool = True,
    generated_questions: int = 4,
    output_root: str | Path = "qa_runs",
    run_id: str | None = None,
    resume: bool = False,
    review_config: Config | str | Path | None = None,
    factuality_config: Config | str | Path | None = None,
    max_batch_failures: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> QARunResult:
    """QA entry point with the same behaviour as ``videocap qa``."""

    if isinstance(annotations, (str, Path)):
        records: list[Mapping[str, Any]] = list(_read_jsonl(Path(annotations)))
    else:
        records = list(annotations)
    generate_llm = LLM(_as_config(config).llm) if config is not None else None
    review_llm = LLM(_as_config(review_config).llm) if review_config is not None else None
    factuality_llm = (
        LLM(_as_config(factuality_config).llm) if factuality_config is not None else None
    )
    return run_qa(
        records,
        output=output,
        report=report,
        split=split,
        include_choices=include_choices,
        generate_llm=generate_llm,
        generated_questions=generated_questions,
        output_root=output_root,
        run_id=run_id,
        resume=resume,
        max_batch_failures=max_batch_failures,
        review_llm=review_llm,
        factuality_llm=factuality_llm,
        should_stop=should_stop,
    )


def run_eval(
    candidates: str | Path | Sequence[Mapping[str, Any]],
    references: Sequence[str | Path | ReferenceSet],
    *,
    split: str = "unspecified",
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    tokenizer: str = "cjk_char",
    factuality: str | Path | Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate annotations against one reference (returns v0.1) or several (v0.2).

    ``factuality`` may be a path to a factuality JSONL/QA report or a mapping of
    ``video_id -> {qa_id: verdict}``; when supplied per-video factuality metrics are added.

    A reference may be a path, a ``NAME=PATH`` string or a :class:`ReferenceSet`.
    """

    if isinstance(candidates, (str, Path)):
        candidate_records: list[Mapping[str, Any]] = list(_read_jsonl(Path(candidates)))
    else:
        candidate_records = list(candidates)
    named: list[ReferenceSet] = []
    for reference in references:
        if isinstance(reference, ReferenceSet):
            named.append(reference)
            continue
        text = str(reference)
        if not isinstance(reference, (str, Path)):
            raise TypeError(
                "references must be paths, NAME=PATH strings or ReferenceSet objects, "
                f"got {type(reference).__name__}"
            )
        if "=" in text and not Path(text).exists():
            name, path = text.split("=", 1)
        else:
            name, path = Path(text).stem, text
        named.append(ReferenceSet(name=name, records=tuple(_read_jsonl(Path(path)))))
    factuality_map: Mapping[str, Mapping[str, Any]] | None = None
    if isinstance(factuality, (str, Path)):
        from videocap.factuality import load_factuality

        factuality_map = load_factuality(factuality)
    elif factuality is not None:
        factuality_map = factuality
    if len(named) == 1:
        return evaluate_dataset(
            candidate_records,
            named[0].records,
            split=split,
            thresholds=thresholds,
            tokenizer=tokenizer,
            factuality=factuality_map,
        )
    return evaluate_references(
        candidate_records,
        named,
        split=split,
        thresholds=thresholds,
        tokenizer=tokenizer,
        factuality=factuality_map,
    )
