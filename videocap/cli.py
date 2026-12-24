"""VideoCap command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM
from videocap.config import Config
from videocap.dataset import load_manifest
from videocap.eval import ReferenceSet, evaluate_dataset, evaluate_references
from videocap.io import atomic_write_json, atomic_write_jsonl
from videocap.pipeline import VideoCap
from videocap.qa import build_qa_record, generate_qa, validate_qa_provenance
from videocap.runner import run
from videocap.schema import validate_qa_record


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"record at line {line_number} must be an object")
            records.append(record)
    if not records:
        raise ValueError(f"JSONL file contains no records: {path}")
    return records


def _reference_sets(specs: list[str]) -> list[ReferenceSet]:
    """Parse ``REFERENCE`` or ``NAME=REFERENCE`` into named reference sets."""

    sets: list[ReferenceSet] = []
    for spec in specs:
        if "=" in spec:
            if not Path(spec).exists():
                name, path = spec.split("=", 1)
            else:
                name, path = Path(spec).stem, spec
        else:
            name, path = Path(spec).stem, spec
        sets.append(ReferenceSet(name=name, records=tuple(_read_jsonl(path))))
    return sets


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="videocap")
    subcommands = parser.add_subparsers(dest="command", required=True)
    command = subcommands.add_parser("run", help="Annotate a local JSONL video manifest")
    command.add_argument("manifest")
    command.add_argument("--config", required=True)
    command.add_argument("--output-root", default="runs")
    command.add_argument("--run-id")
    command.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing --run-id after verifying manifest and config hashes",
    )
    evaluate = subcommands.add_parser("eval", help="Evaluate annotations against references")
    evaluate.add_argument("candidates")
    evaluate.add_argument(
        "references",
        nargs="+",
        metavar="REFERENCE",
        help="One reference JSONL, or NAME=REFERENCE (repeatable for several references)",
    )
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split", default="unspecified")
    qa = subcommands.add_parser("qa", help="Derive grounded QA examples from annotations")
    qa.add_argument("annotations")
    qa.add_argument("--output", required=True)
    qa.add_argument("--split", default="unspecified")
    qa.add_argument(
        "--no-choices",
        action="store_true",
        help="Omit the deterministic temporal-grounding multiple-choice examples",
    )
    qa.add_argument(
        "--config",
        help="LLM config used to add generated short-answer questions",
    )
    qa.add_argument(
        "--generated-questions",
        type=int,
        default=4,
        metavar="N",
        help="Number of LLM-generated questions per video when --config is set",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        config = Config.load(args.config)
        samples = load_manifest(args.manifest)
        pipeline = VideoCap(VLM(config.vlm), LLM(config.llm), config.pipeline)
        result = run(
            pipeline,
            samples,
            config,
            args.manifest,
            args.output_root,
            run_id=args.run_id,
            resume=args.resume,
        )
        print(result.run_dir)
        return 0
    if args.command == "eval":
        candidates = _read_jsonl(args.candidates)
        reference_sets = _reference_sets(args.references)
        if len(reference_sets) == 1:
            report = evaluate_dataset(
                candidates,
                reference_sets[0].records,
                split=args.split,
            )
        else:
            report = evaluate_references(candidates, reference_sets, split=args.split)
        atomic_write_json(Path(args.output).expanduser(), report)
        print(args.output)
        return 0
    if args.command == "qa":
        records = _read_jsonl(args.annotations)
        if args.generated_questions < 1:
            raise ValueError("--generated-questions must be positive")
        llm = LLM(Config.load(args.config).llm) if args.config else None
        output_records: list[dict[str, Any]] = []
        for record in records:
            document = build_qa_record(
                record,
                split=args.split,
                include_choices=not args.no_choices,
            )
            if llm is not None:
                document["examples"].extend(
                    generate_qa(
                        record,
                        llm,
                        split=args.split,
                        count=args.generated_questions,
                    )["examples"]
                )
            validate_qa_provenance(document, record)
            validate_qa_record(document)
            output_records.append(document)
        atomic_write_jsonl(
            Path(args.output).expanduser(),
            output_records,
        )
        print(args.output)
        return 0
    raise AssertionError(f"unknown command: {args.command}")


__all__ = ["main"]
