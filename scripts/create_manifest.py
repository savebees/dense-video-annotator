#!/usr/bin/env python3
"""Build a VideoCap manifest JSONL from explicit local video files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from videocap.io import atomic_write_jsonl
from videocap.media import video_duration_ms

_SPLIT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _video_id(video_path: Path) -> str:
    stem = video_path.stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "video"


def build_manifest(
    video_paths: list[str],
    output: str | Path,
    *,
    split: str | None = None,
) -> int:
    if not video_paths:
        raise ValueError("at least one video path is required")
    if split is not None and not _SPLIT_NAME.fullmatch(split):
        raise ValueError("split must be a plain name")
    output_path = Path(output).expanduser().resolve()
    records = []
    seen: set[str] = set()
    for raw in video_paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"video does not exist: {path}")
        video_id = _video_id(path)
        candidate = video_id
        suffix = 2
        while candidate in seen:
            candidate = f"{video_id}_{suffix}"
            suffix += 1
        seen.add(candidate)
        record: dict[str, object] = {
            "video_id": candidate,
            "video_path": path.as_posix(),
            "duration_ms": video_duration_ms(path),
        }
        if split:
            record["metadata"] = {"split": split}
        records.append(record)
    atomic_write_jsonl(output_path, records)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", help="Video files to include")
    parser.add_argument("--output", default="videos.jsonl", help="Output manifest JSONL")
    parser.add_argument("--split", help="Optional split label stored as metadata.split")
    args = parser.parse_args()
    count = build_manifest(args.videos, args.output, split=args.split)
    print(f"Wrote {count} videos to {Path(args.output).expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
