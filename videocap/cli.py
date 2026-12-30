"""VideoCap command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from videocap.adapters.llm import LLM
from videocap.adapters.vlm import VLM
from videocap.config import Config
from videocap.dataset import load_manifest
from videocap.eval import (
    DEFAULT_TOKENIZER,
    TOKENIZER_MODES,
    ReferenceSet,
    evaluate_dataset,
    evaluate_references,
)
from videocap.io import atomic_write_json, atomic_write_text
from videocap.pipeline import VideoCap
from videocap.qa_runner import run_qa
from videocap.report import render_report
from videocap.runner import run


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


def _format_run_report(result: Any) -> str:
    """Human-readable failure breakdown printed after a run."""

    summary = result.summary
    lines = [
        f"run {summary['run_id']}: {summary['succeeded']}/{summary['videos']} videos succeeded, "
        f"{summary['failed']} failed"
    ]
    failure_summary = summary.get("failures", {})
    if summary["failed"] and isinstance(failure_summary, Mapping):
        by_stage = failure_summary.get("by_stage", {})
        if by_stage:
            lines.append(
                "failed by stage: "
                + ", ".join(f"{stage} x{count}" for stage, count in by_stage.items())
            )
        by_error = failure_summary.get("by_error_type", {})
        if by_error:
            lines.append(
                "failed by error type: "
                + ", ".join(f"{error} x{count}" for error, count in by_error.items())
            )
        details_path = Path(result.run_dir) / "failures.jsonl"
        lines.append(f"details: {details_path} (rerun with --resume to retry failed videos)")
    return "\n".join(lines)


def _format_qa_report(result: Any) -> str:
    summary = result.summary
    line = (
        f"qa run {summary['run_id']}: {summary['succeeded']}/{summary['videos']} videos succeeded, "
        f"{summary['failed']} failed"
    )
    if summary.get("interrupted"):
        line += (
            " (interrupted; completed videos are saved — continue with "
            f"--run-id {summary['run_id']} --resume)"
        )
    elif summary.get("stopped_early"):
        line += " (stopped early)"
    if summary["failed"]:
        line += (
            f"; see {Path(result.run_dir) / 'failures.jsonl'} "
            f"(rerun with --run-id {summary['run_id']} --resume to retry)"
        )
    return line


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
    command.add_argument(
        "--split",
        help="Split label for unannotated videos; defaults to each video's metadata.split",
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
    evaluate.add_argument(
        "--format",
        choices=("json", "csv", "markdown"),
        default="json",
        help="Report format written to --output (default: json)",
    )
    evaluate.add_argument(
        "--factuality",
        help="Optional factuality JSONL (qa output .factuality.jsonl) or QA report JSON",
    )
    evaluate.add_argument(
        "--tokenizer",
        choices=TOKENIZER_MODES,
        default=DEFAULT_TOKENIZER,
        help=(
            "CJK tokenization for lexical metrics (default: cjk_char; "
            "cjk_bigram also scores word order)"
        ),
    )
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
    qa.add_argument(
        "--report",
        help="Optional path for per-example answer-grounding scores and duplicate detection",
    )
    qa.add_argument("--output-root", default="qa_runs", help="Directory for QA run checkpoints")
    qa.add_argument("--run-id", help="Run id used to resume a QA run with --resume")
    qa.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing QA --run-id, skipping videos whose QA was already saved",
    )
    qa.add_argument(
        "--review-config",
        help="Optional LLM config used to review every QA answer against its cited events",
    )
    qa.add_argument(
        "--factuality-config",
        help="Optional LLM config for sentence-level factuality verdicts against cited evidence",
    )
    qa.add_argument(
        "--max-batch-failures",
        type=int,
        metavar="N",
        help="Stop the batch after N consecutive failed videos (saved results are kept)",
    )
    ui = subcommands.add_parser("ui", help="Start the local web interface for runs and results")
    ui.add_argument("--host", default="127.0.0.1", help="Interface to bind")
    ui.add_argument("--port", type=int, default=8765, help="Port to listen on")
    ui.add_argument("--runs-root", default="runs", help="Directory holding annotation runs")
    ui.add_argument(
        "--open", action="store_true", dest="open_browser", help="Open the interface in a browser"
    )
    ui.add_argument("--config", help="Default model/pipeline config shown in the New run form")
    ui.add_argument(
        "--token",
        help=(
            "Require this access token for the UI/API (or set VIDEOCAP_UI_TOKEN); "
            "mandatory for non-loopback hosts"
        ),
    )
    ui.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        help="Extra Host header value accepted by the UI (repeatable)",
    )
    providers = subcommands.add_parser(
        "providers", help="List built-in VLM/LLM provider presets, or write a config for one"
    )
    providers.add_argument(
        "--config", metavar="NAME", help="Provider preset to write as a config file"
    )
    providers.add_argument(
        "--output", help="Write the preset config JSON to this path (use with --config)"
    )
    providers.add_argument(
        "--check",
        action="store_true",
        help=(
            "Check a config: key env, endpoint reachability and model availability (no token spend)"
        ),
    )
    doctor = subcommands.add_parser(
        "doctor",
        help="Check configured VLM/LLM endpoints and key env variables without token spend",
    )
    doctor.add_argument("--config", required=True, help="Config JSON to check")
    qa_summary = subcommands.add_parser(
        "qa-report", help="Aggregate QA quality/LLM review reports from several runs"
    )
    qa_summary.add_argument("inputs", nargs="+", metavar="RUN_OR_REPORT")
    qa_summary.add_argument("--output", required=True)
    qa_summary.add_argument("--format", choices=("json", "markdown", "csv"), default="json")
    eval_summary = subcommands.add_parser(
        "eval-report", help="Aggregate evaluation JSON reports across runs"
    )
    eval_summary.add_argument("inputs", nargs="+", metavar="REPORT_OR_DIR")
    eval_summary.add_argument("--output", required=True)
    eval_summary.add_argument("--format", choices=("json", "markdown", "csv"), default="json")
    revisions = subcommands.add_parser(
        "revisions", help="Show human revision history and field/event diffs for a run"
    )
    revisions.add_argument(
        "--run", required=True, help="Run directory (or run id under --runs-root)"
    )
    revisions.add_argument("--runs-root", default="runs")
    revisions.add_argument("--video", help="One video id; default all annotated videos")
    revisions.add_argument("--revision", type=int, help="Show the diff introduced by this revision")
    revisions.add_argument(
        "--against",
        default="previous",
        help="Commit-style comparison base: previous, original or 0..N",
    )
    revisions.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    revisions.add_argument("--output", help="Optional output path; default prints to stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        config = Config.load(args.config)
        samples = load_manifest(args.manifest, verify_durations=True)
        if args.split:
            if args.resume:
                raise ValueError(
                    "--split cannot be combined with --resume (config/manifest must match)"
                )
            samples = tuple(
                replace(sample, metadata={**sample.metadata, "split": args.split})
                for sample in samples
            )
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
        print(_format_run_report(result), file=sys.stderr)
        return 0
    if args.command == "eval":
        candidates = _read_jsonl(args.candidates)
        reference_sets = _reference_sets(args.references)
        factuality_map = None
        if args.factuality:
            from videocap.factuality import load_factuality

            factuality_map = load_factuality(args.factuality)
        if len(reference_sets) == 1:
            report = evaluate_dataset(
                candidates,
                reference_sets[0].records,
                split=args.split,
                tokenizer=args.tokenizer,
                factuality=factuality_map,
            )
        else:
            report = evaluate_references(
                candidates,
                reference_sets,
                split=args.split,
                tokenizer=args.tokenizer,
                factuality=factuality_map,
            )
        output_path = Path(args.output).expanduser()
        if args.format == "json":
            atomic_write_json(output_path, report)
        else:
            atomic_write_text(output_path, render_report(report, args.format))
        print(args.output)
        return 0
    if args.command == "qa":
        if args.generated_questions < 1:
            raise ValueError("--generated-questions must be positive")
        records = _read_jsonl(args.annotations)
        llm = LLM(Config.load(args.config).llm) if args.config else None
        review_llm = LLM(Config.load(args.review_config).llm) if args.review_config else None
        factuality_llm = (
            LLM(Config.load(args.factuality_config).llm) if args.factuality_config else None
        )
        if (review_llm is not None or factuality_llm is not None) and not args.report:
            raise ValueError("--review-config requires --report to write review verdicts")
        result = run_qa(
            records,
            output=args.output,
            report=args.report,
            split=args.split,
            include_choices=not args.no_choices,
            generate_llm=llm,
            generated_questions=args.generated_questions,
            output_root=args.output_root,
            run_id=args.run_id,
            resume=args.resume,
            max_batch_failures=args.max_batch_failures,
            review_llm=review_llm,
            factuality_llm=factuality_llm,
        )
        print(args.output)
        print(_format_qa_report(result), file=sys.stderr)
        return 0
    if args.command == "providers":
        from videocap.providers import get_preset, preset_table

        if args.check:
            if args.config:
                cfg = Config.from_dict(get_preset(args.config).config_document())
            elif args.output:
                cfg = Config.load(args.output)
            else:
                raise ValueError("--check requires --config NAME or --output FILE")
            _run_doctor(cfg)
            return 0
        if args.config:
            preset = get_preset(args.config)
            output = args.output or f"configs/{preset.name}.json"
            atomic_write_json(Path(output).expanduser(), preset.config_document())
            print(output)
            return 0
        if args.output:
            raise ValueError("--output requires --config NAME")
        table = preset_table()
        width = max(len(item["name"]) for item in table)
        print(f"{'name'.ljust(width)}  kind   vlm model / llm model")
        for item in table:
            label = f"{item['name'].ljust(width)}  {item['kind']:5s}"
            models = f"{item['vlm_model']} / {item['llm_model']}  [{item['vlm_api_key_env']}]"
            print(f"{label}  {models}")
        return 0
    if args.command == "doctor":
        _run_doctor(Config.load(args.config))
        return 0
    if args.command in {"qa-report", "eval-report"}:
        from videocap.aggregate import (
            aggregate_eval_reports,
            aggregate_qa_reports,
            render_summary,
        )

        report = (
            aggregate_qa_reports(args.inputs)
            if args.command == "qa-report"
            else aggregate_eval_reports(args.inputs)
        )
        if args.format == "json":
            atomic_write_json(Path(args.output).expanduser(), report)
        else:
            atomic_write_text(Path(args.output).expanduser(), render_summary(report, args.format))
        print(args.output)
        return 0
    if args.command == "revisions":
        from videocap.revisions import (
            render_diff_text,
            render_history_markdown,
            revision_history,
            run_history,
            video_diff,
        )

        root = Path(args.run).expanduser()
        if not root.is_dir():
            root = Path(args.runs_root).expanduser() / args.run
        if not root.is_dir():
            raise FileNotFoundError(f"run directory not found: {args.run}")
        if args.revision is not None:
            if not args.video:
                raise ValueError("--revision requires --video")
            if args.format == "markdown":
                raise ValueError("a revision diff supports text or json, not markdown")
            try:
                against = (
                    None
                    if args.against == "previous"
                    else (0 if args.against == "original" else int(args.against))
                )
            except ValueError as exc:
                raise ValueError("--against must be previous, original or 0..N") from exc
            try:
                delta = video_diff(root, args.video, args.revision, from_revision=against)
            except KeyError as exc:
                raise ValueError(f"unknown video or revision: {exc}") from exc
            rendered = (
                json.dumps(delta, ensure_ascii=False, indent=2) + "\n"
                if args.format == "json"
                else render_diff_text(delta)
            )
        elif args.video:
            try:
                detail = revision_history(root, args.video)
            except KeyError as exc:
                raise ValueError(f"video has no annotation: {args.video}") from exc
            if args.format == "json":
                rendered = json.dumps(detail, ensure_ascii=False, indent=2) + "\n"
            else:
                rendered = render_history_markdown({"run_id": root.name, "videos": [detail]})
        else:
            document = run_history(root)
            rendered = (
                json.dumps(document, ensure_ascii=False, indent=2) + "\n"
                if args.format == "json"
                else render_history_markdown(document)
            )
        if args.output:
            output = Path(args.output).expanduser()
            if args.format == "json":
                payload = (
                    delta if args.revision is not None else (detail if args.video else document)
                )
                atomic_write_json(output, payload)
            else:
                atomic_write_text(output, rendered)
            print(output)
        else:
            print(rendered, end="")
        return 0
    if args.command == "ui":
        from videocap.ui import serve

        serve(
            args.host,
            args.port,
            runs_root=args.runs_root,
            open_browser=args.open_browser,
            config_path=args.config,
            access_token=args.token,
            allowed_hosts=args.allowed_hosts,
        )
        return 0
    raise AssertionError(f"unknown command: {args.command}")


def _run_doctor(cfg: Config) -> None:
    from videocap.providers import doctor_model, find_literal_secrets, validate_provider_fields

    for path in find_literal_secrets(cfg):
        print(f"WARN: literal secret found at {path}")
    for warning in validate_provider_fields(cfg):
        print(f"WARN: {warning}")
    failures = 0
    for role, model in (("vlm", cfg.vlm), ("llm", cfg.llm)):
        result = doctor_model(role, model)
        status = result["status"]
        icon = "OK  " if status == "ok" else "FAIL"
        if status != "ok":
            failures += 1
        print(
            f"{icon} {role}: model={result['model']} kind={result['kind']} "
            f"key_env={result['api_key_env']} key_set={result['key_set']} status={status}"
        )
        print(f"     {result.get('detail', '')}")
        if result.get("served_models"):
            print("     served: " + ", ".join(result["served_models"][:8]))
        if status == "model_missing" and result["kind"] == "local":
            if "ollama" in model.base_url:
                print(f"     fix: ollama pull {model.model}")
            elif "8000" in model.base_url:
                print(f"     fix: vllm serve {model.model} --port 8000")
    print("doctor summary:", "all checks passed" if not failures else f"{failures} check(s) failed")
    if failures:
        raise SystemExit(1)


__all__ = ["main"]
