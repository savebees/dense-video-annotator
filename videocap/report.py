"""Render evaluation reports as CSV or Markdown for quick human review."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from typing import Any


def _single_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    metric_names = list(report["aggregate"])
    rows: list[dict[str, Any]] = []
    for record in report["records"]:
        row: dict[str, Any] = {
            "kind": "video",
            "name": record["video_id"],
            "video_id": record["video_id"],
            "accepted": record["accepted"],
        }
        row.update({name: record["metrics"][name] for name in metric_names})
        row.update(
            {
                f"caption_f1_{dimension}": value
                for dimension, value in record["caption_f1_by_dimension"].items()
            }
        )
        rows.append(row)
    aggregate = {
        "kind": "aggregate",
        "name": "aggregate",
        "video_id": "",
        "accepted": report["accepted"],
    }
    aggregate.update({name: report["aggregate"][name] for name in metric_names})
    rows.append(aggregate)
    return rows


def _multi_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    metric_names = list(report["comparison"])
    rows: list[dict[str, Any]] = []
    for entry in report["references"]:
        row: dict[str, Any] = {
            "kind": "reference",
            "name": entry["name"],
            "video_id": "",
            "accepted": entry["accepted"],
        }
        row.update({name: entry["aggregate"].get(name) for name in metric_names})
        rows.append(row)
    for video in report["per_video"]:
        for reference_name, details in video["references"].items():
            row = {
                "kind": "video",
                "name": reference_name,
                "video_id": video["video_id"],
                "accepted": details["accepted"],
            }
            row.update({name: details["metrics"].get(name) for name in metric_names})
            rows.append(row)
    return rows


def _rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    if report["schema_version"] == "videocap-eval/v0.1":
        return _single_rows(report)
    return _multi_rows(report)


def render_eval_rows(report: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    rows = _rows(report)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields, rows


def render_csv(report: Mapping[str, Any]) -> str:
    fields, rows = render_eval_rows(report)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: _cell(row.get(name)) for name in fields})
    return buffer.getvalue()


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _md_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return _cell(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    fields, rows = render_eval_rows(report)
    lines = [
        f"# VideoCap evaluation — split `{report['split']}`",
        "",
        f"Videos: {report['videos']} · schema `{report['schema_version']}`",
    ]
    if report["schema_version"] == "videocap-eval/v0.1":
        lines += [
            f"Accepted: {report['accepted']}/{report['videos']} "
            f"({report['accepted'] / report['videos']:.1%})",
            "",
        ]
    elif "comparison" in report:
        winners = []
        for metric, cell in report["comparison"].items():
            label = cell["winner"] if cell["winner"] is not None else "tie"
            winners.append(f"{metric}: {label}")
        if winners:
            lines += ["Best reference per metric (JSON comparison has direction):", ""]
            lines += [f"- {item}" for item in winners]
            lines.append("")
    lines += [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_value(row.get(name)) for name in fields) + " |")
    return "\n".join(lines) + "\n"


def render_report(report: Mapping[str, Any], output_format: str) -> str:
    if output_format == "csv":
        return render_csv(report)
    if output_format == "markdown":
        return render_markdown(report)
    raise ValueError(f"unsupported report format: {output_format}")


__all__ = ["render_csv", "render_eval_rows", "render_markdown", "render_report"]
