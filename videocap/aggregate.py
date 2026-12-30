"""Dataset-level views over QA/review and evaluation reports from several runs.

Aggregation is read-only and deterministic: no LLM calls, no mutation of the source reports.
The collection records the source path for every run so a report can be reproduced or audited.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from videocap.factuality import FACTUALITY_VERDICTS


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return document


def _qa_report_candidates(run_dir: Path) -> list[Path]:
    default = run_dir / "qa-report.json"
    if default.is_file():
        return [default]
    reports = run_dir / "qa_reports"
    if not reports.is_dir():
        return []
    paths = [
        reports / "latest.json",
        reports / "latest.none.json",
        reports / "latest.reviewed.json",
    ]
    existing = [p for p in paths if p.is_file()]
    if existing:
        return existing
    return sorted(reports.glob("qa-report*.json"))


def _select_latest(paths: Sequence[Path]) -> Path | None:
    if not paths:
        return None
    indexed = []
    for index, path in enumerate(paths):
        try:
            data = _read_json(path)
        except (OSError, ValueError):
            continue
        if "report" in data and "videos" not in data:
            target = Path(data["report"])
            if not target.is_file():
                continue
            path = target
        created = data.get("created_at") or data.get("generated_at") or ""
        review_rank = 1 if data.get("review_requested", True) else 0
        indexed.append((str(created), review_rank, index, path))
    return max(indexed, key=lambda item: item[:3])[3] if indexed else None


def _resolve_qa_inputs(inputs: Iterable[str | Path]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"QA report input not found: {raw}")
        if path.is_dir() and (path / "annotations.jsonl").is_file():
            candidates = _qa_report_candidates(path)
            selected = _select_latest(candidates)
            if selected is None:
                continue
            found.append((path.name, selected))
            continue
        if path.is_dir():
            for attempt in _select_latest_candidates(path):
                found.extend(attempt)
            continue
        found.append(
            (path.parent.name if path.name.startswith(("qa-report", "latest")) else path.name, path)
        )
    # De-duplicate a report reached both explicitly and as part of a directory.
    unique: list[tuple[str, Path]] = []
    for run_id, path in found:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append((run_id, path))
    return unique


def _select_latest_candidates(path: Path) -> list[list[tuple[str, Path]]]:
    result = []
    for child in sorted(path.iterdir()):
        if not child.is_dir():
            continue
        if (child / "annotations.jsonl").is_file():
            selected = _select_latest(_qa_report_candidates(child))
            if selected is not None:
                result.append([(child.name, selected)])
        else:
            result.extend(_select_latest_candidates(child))
    return result


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _summarize_factuality(factuality: Mapping[str, Any]) -> dict[str, Any]:
    counts = {verdict: 0 for verdict in FACTUALITY_VERDICTS}
    for entry in factuality.values():
        verdict = entry.get("verdict") if isinstance(entry, Mapping) else None
        if verdict in counts:
            counts[verdict] += 1
    total = sum(counts.values())
    return {
        "answers": total,
        "claims": sum(
            len(entry.get("claims") or [])
            for entry in factuality.values()
            if isinstance(entry, Mapping)
        ),
        **counts,
    }


def aggregate_qa_reports(inputs: Iterable[str | Path]) -> dict[str, Any]:
    """Aggregate multiple run directories or QA report files into one dataset view.

    A directory that looks like a run (contains annotations.jsonl) contributes its selected
    QA report. A directory containing run subdirectories contributes each run's selected
    report. Plain report files are read as-is. Duplicate (run_id, video_id, qa_id) entries
    are refused so a silent double count cannot happen.
    """

    sources = _resolve_qa_inputs(inputs)
    by_reason: dict[str, int] = {}
    verdicts = {"supported": 0, "unsupported": 0, "uncertain": 0}
    by_model: dict[str, dict[str, int]] = {}
    videos: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    groundings: list[float] = []
    rejected_total = 0
    factuality_counts = {verdict: 0 for verdict in FACTUALITY_VERDICTS}
    factuality_claims = 0
    factuality_answers = 0
    factuality_by_model: dict[str, dict[str, int]] = {}
    for run_id, path in sources:
        report = _read_json(path)
        if not str(report.get("schema_version", "")).startswith("videocap-qa-report/"):
            raise ValueError(f"not a QA quality report: {path}")
        for video in report.get("videos", []):
            video_id = str(video.get("video_id", ""))
            for qa_id in video.get("answer_grounding_f1") or {}:
                key = (run_id, video_id, qa_id)
                if key in seen:
                    raise ValueError(f"duplicate QA example across inputs: {key}")
                seen.add(key)
            for _qa_id, score in (video.get("answer_grounding_f1") or {}).items():
                if isinstance(score, (int, float)) and math.isfinite(score):
                    groundings.append(float(score))
            for reason, count in (video.get("rejected_by_reason") or {}).items():
                by_reason[str(reason)] = by_reason.get(str(reason), 0) + int(count)
            rejected_total += int(video.get("rejected_total", 0))
            for verdict_entry in (video.get("factuality") or {}).values():
                verdict = verdict_entry.get("verdict")
                if verdict in factuality_counts:
                    factuality_counts[verdict] += 1
                model = str(verdict_entry.get("model") or "unknown")
                bucket_model = factuality_by_model.setdefault(
                    model, {item: 0 for item in FACTUALITY_VERDICTS}
                )
                if verdict in bucket_model:
                    bucket_model[verdict] += 1
                factuality_claims += len(verdict_entry.get("claims") or [])
                factuality_answers += 1
            for review in (video.get("reviews") or {}).values():
                verdict = review.get("verdict", "uncertain")
                verdicts[verdict] = verdicts.get(verdict, 0) + 1
                model = str(review.get("model") or "unknown")
                bucket = by_model.setdefault(
                    model, {"supported": 0, "unsupported": 0, "uncertain": 0}
                )
                bucket[verdict] = bucket.get(verdict, 0) + 1
            videos.append(
                {
                    "run_id": run_id,
                    "report": str(path),
                    "video_id": video_id,
                    "split": video.get("split", "unspecified"),
                    "examples": int(video.get("examples", 0)),
                    "rejected_total": int(video.get("rejected_total", 0)),
                    "rejected_by_reason": dict(video.get("rejected_by_reason") or {}),
                    "duplicate_questions": list(video.get("duplicate_questions") or []),
                    "reviewed": bool(video.get("reviews")),
                    "factuality_answers": len(video.get("factuality") or {}),
                    "factuality_summary": _summarize_factuality(video.get("factuality") or {}),
                }
            )
    return {
        "schema_version": "videocap-qa-summary/v0.1",
        "runs": len(sources),
        "videos": len(videos),
        "examples": sum(item["examples"] for item in videos),
        "reviewed_videos": sum(1 for item in videos if item["reviewed"]),
        "unreviewed_videos": sum(1 for item in videos if not item["reviewed"]),
        "rejected_total": rejected_total,
        "rejected_by_reason": dict(sorted(by_reason.items())),
        "factuality": {
            "answers": factuality_answers,
            "claims": factuality_claims,
            **factuality_counts,
            "by_model": factuality_by_model,
        },
        "grounding_f1": {
            "count": len(groundings),
            "mean": _mean(groundings),
            "min": round(min(groundings), 6) if groundings else None,
        },
        "reviews": verdicts,
        "review_by_model": by_model,
        "sources": [{"run_id": run_id, "report": str(path)} for run_id, path in sources],
        "records": videos,
    }


def aggregate_eval_reports(inputs: Iterable[str | Path]) -> dict[str, Any]:
    """Aggregate evaluation JSON reports (single or multi-reference) across runs.

    Per-run values stay in ``runs``. Dataset means are unweighted means of report-level values
    so a large run cannot dominate a small run's score; counts are always summed.
    """

    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"evaluation report not found: {raw}")
        if path.is_dir():
            fs = sorted(path.glob("*.json"))
            if not fs:
                raise ValueError(f"no evaluation JSON reports in directory: {raw}")
            paths.extend(fs)
        else:
            paths.append(path)
    runs: list[dict[str, Any]] = []
    metric_values: dict[str, list[float]] = {}
    for path in paths:
        report = _read_json(path)
        schema = report.get("schema_version")
        if schema not in {"videocap-eval/v0.1", "videocap-eval/v0.2"}:
            raise ValueError(f"not an evaluation report: {path}")
        if schema == "videocap-eval/v0.2":
            aggregates = [
                {
                    "name": entry["name"],
                    "aggregate": entry["aggregate"],
                    "accepted": entry["accepted"],
                }
                for entry in report.get("references", [])
            ]
            splits = [report.get("split", "unspecified")]
            total_videos = report.get("videos", 0)
        else:
            aggregates = [
                {
                    "name": "default",
                    "aggregate": report["aggregate"],
                    "accepted": report["accepted"],
                }
            ]
            splits = [report.get("split", "unspecified")]
            total_videos = report.get("videos", 0)
        for entry in aggregates:
            for metric, value in entry["aggregate"].items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    metric_values.setdefault(metric, []).append(float(value))
        runs.append(
            {
                "path": str(path),
                "schema_version": schema,
                "split": splits,
                "videos": total_videos,
                "accepted": aggregates[0]["accepted"] if aggregates else 0,
                "aggregates": aggregates,
            }
        )
    return {
        "schema_version": "videocap-eval-summary/v0.1",
        "runs": len(runs),
        "videos": sum(run["videos"] for run in runs),
        "accepted": sum(run["accepted"] for run in runs),
        "metrics_mean": {key: _mean(values) for key, values in sorted(metric_values.items())},
        "metric_min": {key: round(min(values), 6) for key, values in sorted(metric_values.items())},
        "metric_max": {key: round(max(values), 6) for key, values in sorted(metric_values.items())},
        "sources": [run["path"] for run in runs],
        "records": runs,
    }


def render_qa_summary_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# VideoCap QA summary",
        "",
        f"Runs: {report['runs']} · videos: {report['videos']} · examples: {report['examples']}",
        f"Reviewed: {report['reviewed_videos']} · unreviewed: {report['unreviewed_videos']} · "
        f"rejected: {report['rejected_total']} · grounding F1 mean: "
        f"{report['grounding_f1']['mean'] if report['grounding_f1']['mean'] is not None else '—'}",
        "",
        "| run | video | examples | rejected | reviewed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in report["records"]:
        lines.append(
            f"| {str(record['run_id'])} | {record['video_id']} | "
            f"{record['examples']} | {record['rejected_total']} | {record['reviewed']} |"
        )
    return "\n".join(lines) + "\n"


def render_eval_summary_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# VideoCap evaluation summary",
        "",
        f"Runs: {report['runs']} · videos: {report['videos']} · accepted: {report['accepted']}",
        "",
        "| report | videos | accepted |",
        "| --- | --- | --- |",
    ]
    for record in report["records"]:
        lines.append(f"| {record['path']} | {record['videos']} | {record['accepted']} |")
    return "\n".join(lines) + "\n"


def _csv_text(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    return buffer.getvalue()


def render_summary(report: Mapping[str, Any], output_format: str) -> str:
    schema = report.get("schema_version")
    if schema == "videocap-qa-summary/v0.1":
        records = report["records"]
        fields = ["run_id", "video_id", "split", "examples", "rejected_total", "reviewed"]
        if output_format == "csv":
            return _csv_text(records, fields)
        if output_format == "markdown":
            return render_qa_summary_markdown(report)
    elif schema == "videocap-eval-summary/v0.1":
        records = report["records"]
        fields = ["path", "videos", "accepted"]
        if output_format == "csv":
            return _csv_text(records, fields)
        if output_format == "markdown":
            return render_eval_summary_markdown(report)
    elif output_format == "json":
        return json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"unsupported summary format: {output_format}")


__all__ = [
    "aggregate_eval_reports",
    "aggregate_qa_reports",
    "render_eval_summary_markdown",
    "render_qa_summary_markdown",
    "render_summary",
]
