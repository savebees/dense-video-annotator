"""Read-only inspection of human revisions, aligned by caption field and event id."""

from __future__ import annotations

import difflib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from videocap.structured import DIMENSIONS


def _json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return document


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"expected an object at {path}:{number}")
        records.append(item)
    return records


def _parts(record: Mapping[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    captions = {key: str(record.get("captions", {}).get(key, "")) for key in DIMENSIONS}
    events = list(record.get("events", []))
    ids = [event.get("event_id") for event in events]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("revision events must have unique non-empty event_id values")
    return captions, events


def diff_records(
    before: Mapping[str, Any], after: Mapping[str, Any], *, from_revision: int, to_revision: int
) -> dict[str, Any]:
    """Compare captions by name; pair events by event_id (never by position).

    Edits store a new list; additions and removals are not matched heuristically. Within a
    changed event only ``start_ms``, ``end_ms``, ``caption`` and ``evidence_frames_ms`` are
    reported as structured fields, with unknown fields included when they differ.
    """

    old_captions, old_events = _parts(before)
    new_captions, new_events = _parts(after)
    before_by_id = {event["event_id"]: event for event in old_events}
    after_by_id = {event["event_id"]: event for event in new_events}
    changed = []
    for event_id in after_by_id:
        if event_id not in before_by_id:
            continue
        old, new = before_by_id[event_id], after_by_id[event_id]
        keys = list(dict.fromkeys([*old, *new]))
        fields = {
            key: {"before": old.get(key), "after": new.get(key)}
            for key in keys
            if old.get(key) != new.get(key)
        }
        if fields:
            changed.append({"event_id": event_id, "fields": fields})
    return {
        "schema_version": "videocap-revision-diff/v0.1",
        "video_id": after.get("video_id", before.get("video_id")),
        "from_revision": from_revision,
        "to_revision": to_revision,
        "captions": {
            key: {"before": old_captions[key], "after": new_captions[key]}
            for key in DIMENSIONS
            if old_captions[key] != new_captions[key]
        },
        "events": {
            "added": [event for event in new_events if event["event_id"] not in before_by_id],
            "removed": [event for event in old_events if event["event_id"] not in after_by_id],
            "changed": changed,
        },
    }


def _summary(diff: Mapping[str, Any]) -> list[str]:
    parts = [f"caption:{key}" for key in diff["captions"]]
    for event in diff["events"]["added"]:
        parts.append(f"event:{event['event_id']} (+added)")
    for event in diff["events"]["removed"]:
        parts.append(f"event:{event['event_id']} (-removed)")
    for event in diff["events"]["changed"]:
        parts.extend(f"event:{event['event_id']}:{key}" for key in event["fields"])
    return parts


def revision_history(run_dir: str | Path, video_id: str) -> dict[str, Any]:
    """Return the base annotation, all revisions for one video and their change summaries."""

    root = Path(run_dir)
    original = next(
        (
            record
            for record in _jsonl(root / "annotations.jsonl")
            if record.get("video_id") == video_id
        ),
        None,
    )
    if original is None:
        raise KeyError(video_id)
    entries_by_number: dict[int, dict[str, Any]] = {}
    duplicates: set[int] = set()
    for stored in _jsonl(root / "revisions.jsonl"):
        if stored.get("video_id") != video_id:
            continue
        number = stored["revision"]
        if number in entries_by_number and entries_by_number[number] != stored:
            duplicates.add(number)
        entries_by_number[number] = stored
    if duplicates:
        raise ValueError(f"conflicting stored revisions for {video_id!r}: {sorted(duplicates)}")
    entries = [entries_by_number[n] for n in sorted(entries_by_number)]
    history = []
    previous = original
    for position, item in enumerate(entries, 1):
        number = item["revision"]
        if isinstance(number, bool) or number != position:
            raise ValueError(f"revision sequence for {video_id!r} must be 1..N (found {number!r})")
        record = item.get("record")
        if not isinstance(record, dict) or record.get("video_id") != video_id:
            raise ValueError(f"revision {number} of {video_id!r} has no matching record")
        delta = diff_records(previous, record, from_revision=position - 1, to_revision=number)
        history.append(
            {
                "revision": number,
                "created_at": item.get("created_at"),
                "source_sha256": item.get("source_sha256"),
                "from_revision": position - 1,
                "changes": _summary(delta),
                "diff": delta,
            }
        )
        previous = record
    return {"video_id": video_id, "original": original, "current": previous, "history": history}


def run_history(run_dir: str | Path) -> dict[str, Any]:
    """Full revision history for every video in a run (including unrevised originals)."""

    root = Path(run_dir)
    records = _jsonl(root / "annotations.jsonl")
    if not records:
        raise ValueError(f"no annotations in {root}")
    videos = [revision_history(root, record["video_id"]) for record in records]
    return {
        "schema_version": "videocap-revision-history/v0.1",
        "run_id": root.name,
        "videos": videos,
    }


def video_diff(
    run_dir: str | Path, video_id: str, revision: int, *, from_revision: int | None = None
) -> dict[str, Any]:
    """Compare revision N with its predecessor (or an explicit earlier revision/base)."""

    data = revision_history(run_dir, video_id)
    count = len(data["history"])
    if isinstance(revision, bool) or not 1 <= revision <= count:
        raise KeyError(revision)
    start = revision - 1 if from_revision is None else from_revision
    if isinstance(start, bool) or not 0 <= start <= revision:
        raise ValueError("from_revision must be 0 (original annotation) through revision")
    before = data["original"] if start == 0 else _revision_record(Path(run_dir), video_id, start)
    after = _revision_record(Path(run_dir), video_id, revision)
    return diff_records(before, after, from_revision=start, to_revision=revision)


def _revision_record(root: Path, video_id: str, revision: int) -> dict[str, Any]:
    for item in _jsonl(root / "revisions.jsonl"):
        if item.get("video_id") == video_id and item.get("revision") == revision:
            return item["record"]
    raise KeyError(revision)


def render_history_markdown(document: Mapping[str, Any]) -> str:
    escaped = lambda value: str(value).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = [f"# Revision history — `{document['run_id']}`", ""]
    if not document["videos"]:
        return "\n".join([*lines, "No annotated videos.", ""])
    lines += ["| video | revision | created_at | changes |", "| --- | --- | --- | --- |"]
    for video in document["videos"]:
        for entry in video["history"]:
            lines.append(
                f"| {escaped(video['video_id'])} | r{entry['revision']} | "
                f"{escaped(entry['created_at'])} | "
                f"{escaped(', '.join(entry['changes']) or 'no changes')} |"
            )
    return "\n".join(lines) + "\n"


def render_diff_text(delta: Mapping[str, Any]) -> str:
    lines = [
        f"{delta['video_id']}: r{delta['from_revision']} → r{delta['to_revision']}",
    ]
    for key, pair in delta["captions"].items():
        lines += [f"caption {key}:", f"- {pair['before']}", f"+ {pair['after']}"]
    for event in delta["events"]["added"]:
        lines.append(f"+ event {event['event_id']}: {event['caption']}")
    for event in delta["events"]["removed"]:
        lines.append(f"- event {event['event_id']}: {event['caption']}")
    for event in delta["events"]["changed"]:
        for key, pair in event["fields"].items():
            if isinstance(pair["before"], str) and isinstance(pair["after"], str):
                old, new = pair["before"].splitlines(), pair["after"].splitlines()
                lines += [f"event {event['event_id']}.{key}:"]
                for line in difflib.unified_diff(
                    old, new, fromfile="before", tofile="after", lineterm=""
                ):
                    lines.append(line)
            else:
                lines.append(
                    f"event {event['event_id']}.{key}: {pair['before']!r} → {pair['after']!r}"
                )
    if len(lines) == 1:
        lines.append("No changes.")
    return "\n".join(lines) + "\n"


__all__ = [
    "diff_records",
    "render_diff_text",
    "render_history_markdown",
    "revision_history",
    "run_history",
    "video_diff",
]
