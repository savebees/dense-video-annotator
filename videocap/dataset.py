"""Local JSONL video manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from videocap.media import DURATION_TOLERANCE_MS, check_video_duration
from videocap.structured import VideoSample


def manifest_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


def load_manifest(
    path: str | Path,
    *,
    require_video_files: bool = True,
    verify_durations: bool = False,
    duration_tolerance_ms: int = DURATION_TOLERANCE_MS,
) -> tuple[VideoSample, ...]:
    """Load and validate a JSONL manifest.

    When ``verify_durations`` is enabled (the ``videocap run`` CLI does this), every
    video is probed with ``ffprobe`` and a mismatch with ``duration_ms`` raises
    :class:`videocap.media.MediaProbeError` before any model calls are made.
    """

    manifest = Path(path).expanduser().resolve()
    samples: list[VideoSample] = []
    video_ids: set[str] = set()
    with manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record: Any = json.loads(line)
                if not isinstance(record, dict):
                    raise TypeError("record must be an object")
                video_path = Path(record["video_path"]).expanduser()
                if not video_path.is_absolute():
                    video_path = (manifest.parent / video_path).resolve()
                if require_video_files and not video_path.is_file():
                    raise FileNotFoundError(f"video does not exist: {video_path}")
                metadata = record.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise TypeError("metadata must be an object")
                sample = VideoSample(
                    video_id=record["video_id"],
                    video_path=video_path,
                    duration_ms=record["duration_ms"],
                    metadata=metadata,
                )
                if sample.video_id in video_ids:
                    raise ValueError(f"duplicate video_id: {sample.video_id}")
                video_ids.add(sample.video_id)
                samples.append(sample)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid manifest record at {manifest}:{line_number}: {exc}"
                ) from exc
    if not samples:
        raise ValueError(f"manifest contains no videos: {manifest}")
    if verify_durations:
        for sample in samples:
            check_video_duration(
                sample.video_path,
                sample.duration_ms,
                tolerance_ms=duration_tolerance_ms,
            )
    return tuple(samples)


__all__ = ["load_manifest", "manifest_sha256"]
