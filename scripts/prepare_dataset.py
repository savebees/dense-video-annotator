#!/usr/bin/env python3
"""Build a VideoCap JSONL manifest from a directory of videos."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from videocap.dataset import load_manifest
from videocap.io import atomic_write_jsonl
from videocap.media import video_duration_ms

VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}

_SPLIT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _split_records(video_dir: str | Path) -> list[tuple[str, Path]]:
    """Pair every video with its first-level directory under ``video_dir``."""

    root = Path(video_dir).expanduser().resolve()
    pairs: list[tuple[str, Path]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        if len(parts) < 2:
            raise ValueError(
                f"video {relative} is not inside a split directory; with --split-by-dir every "
                "video must live under a first-level directory such as train/ or test/"
            )
        split = parts[0]
        if not _SPLIT_NAME.fullmatch(split):
            raise ValueError(
                f"split directory name {split!r} for {relative} is not a plain name "
                "(letters, digits, dot, underscore, hyphen)"
            )
        pairs.append((split, path))
    return pairs


def _record(video_path: Path, output_path: Path, video_id: str) -> dict[str, object]:
    return {
        "video_id": video_id,
        "video_path": Path(os.path.relpath(video_path, output_path.parent)).as_posix(),
        "duration_ms": video_duration_ms(video_path),
    }


def prepare_split_dataset(
    video_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, int]:
    """Write one manifest per first-level split directory (train/, test/, ...).

    Each manifest is placed at ``output_dir/<split>.jsonl``, and every record carries
    ``"metadata": {"split": <<split>>}``. Returns ``{split: video count}``.
    """

    root = Path(video_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    pairs = _split_records(root)
    if not pairs:
        raise ValueError(f"no supported videos found in {root}")

    by_split: dict[str, list[Path]] = {}
    for split, video_path in pairs:
        by_split.setdefault(split, []).append(video_path)

    all_ids: set[str] = set()
    outputs: dict[str, list[dict[str, object]]] = {}
    counts: dict[str, int] = {}
    for split, videos in by_split.items():
        output_path = destination / f"{split}.jsonl"
        records: list[dict[str, object]] = []
        for video_path in videos:
            relative = video_path.relative_to(root)
            video_id = relative.with_suffix("").as_posix().replace("/", "__")
            if video_id in all_ids:
                raise ValueError(f"duplicate video_id after normalization: {video_id}")
            all_ids.add(video_id)
            record = _record(video_path, output_path, video_id)
            record["metadata"] = {"split": split}
            records.append(record)
        outputs[str(output_path)] = records
        counts[split] = len(records)

    for output_path, records in outputs.items():
        atomic_write_jsonl(Path(output_path), records)
        load_manifest(output_path, verify_durations=False)
    return counts


def prepare_dataset(video_dir: str | Path, output: str | Path) -> int:
    root = Path(video_dir).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    videos = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if not videos:
        raise ValueError(f"no supported videos found in {root}")

    records = []
    video_ids: set[str] = set()
    for video_path in videos:
        relative = video_path.relative_to(root)
        video_id = relative.with_suffix("").as_posix().replace("/", "__")
        if video_id in video_ids:
            raise ValueError(f"duplicate video_id after normalization: {video_id}")
        video_ids.add(video_id)
        records.append(_record(video_path, output_path, video_id))

    atomic_write_jsonl(output_path, records)
    load_manifest(output_path)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", help="Directory scanned recursively for videos")
    parser.add_argument("--output", default="videos.jsonl", help="Output JSONL manifest")
    parser.add_argument(
        "--split-by-dir",
        action="store_true",
        help=(
            "Treat each first-level directory under video_dir (train/, test/, ...) as a "
            "split; write <output_dir>/<split>.jsonl and record metadata.split"
        ),
    )
    args = parser.parse_args()
    if args.split_by_dir:
        counts = prepare_split_dataset(args.video_dir, args.output)
        destination = Path(args.output).expanduser().resolve()
        for split, count in counts.items():
            print(f"Wrote {count} videos to {destination / f'{split}.jsonl'}")
        return 0
    count = prepare_dataset(args.video_dir, args.output)
    print(f"Wrote {count} videos to {Path(args.output).expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
