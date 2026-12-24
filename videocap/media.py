"""ffprobe-based media inspection used for dataset preparation and validation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

DURATION_TOLERANCE_MS = 500
"""Allowed gap between a manifest ``duration_ms`` and the probed video stream duration."""


class MediaProbeError(ValueError):
    """A video file could not be probed for an unambiguous duration."""


def _run_ffprobe(args: list[str], path: Path) -> str:
    try:
        completed = subprocess.run(
            ["ffprobe", "-v", "error", *args, str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:  # ffprobe missing or not on PATH
        raise MediaProbeError("ffprobe is not installed or not on PATH") from exc
    if completed.returncode != 0:
        lines = (completed.stderr or completed.stdout).strip().splitlines()
        reason = lines[-1] if lines else f"exit code {completed.returncode}"
        raise MediaProbeError(f"ffprobe could not read {path}: {reason}")
    return completed.stdout


def _packet_duration_ms(path: Path) -> int:
    """Fall back to the end of the last video packet when no header duration exists."""

    output = _run_ffprobe(
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
        ],
        path,
    )
    end_ms = 0
    for line in output.splitlines():
        fields = line.strip().split(",")
        if len(fields) < 2:
            continue
        try:
            pts_ms = round(float(fields[0]) * 1_000)
            duration_ms = round(float(fields[1]) * 1_000)
        except ValueError:
            continue
        end_ms = max(end_ms, pts_ms + duration_ms)
    return end_ms


def video_duration_ms(video_path: str | Path) -> int:
    """Return the duration of the first video stream in milliseconds.

    The stream duration is preferred, then the container duration; when both are
    unavailable the end of the last video packet is used. A file without a video
    stream raises :class:`MediaProbeError`.
    """

    path = Path(video_path)
    output = _run_ffprobe(
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type,duration:format=duration",
            "-of",
            "json",
        ],
        path,
    )
    try:
        document: dict[str, Any] = json.loads(output)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"ffprobe returned invalid JSON for {path}") from exc
    streams = [
        stream for stream in document.get("streams", []) if stream.get("codec_type") == "video"
    ]
    if not streams:
        raise MediaProbeError(f"no video stream found in {path}")
    for candidate in (
        streams[0].get("duration"),
        document.get("format", {}).get("duration"),
    ):
        if candidate in (None, "", "N/A"):
            continue
        try:
            duration_ms = round(float(candidate) * 1_000)
        except (TypeError, ValueError):
            continue
        if duration_ms > 0:
            return duration_ms
    packet_ms = _packet_duration_ms(path)
    if packet_ms <= 0:
        raise MediaProbeError(f"video stream has no timestamped packets: {path}")
    return packet_ms


def check_video_duration(
    video_path: str | Path,
    declared_duration_ms: int,
    *,
    tolerance_ms: int = DURATION_TOLERANCE_MS,
) -> int:
    """Fail fast when a manifest duration disagrees with the probed video duration."""

    path = Path(video_path)
    measured = video_duration_ms(path)
    if abs(measured - declared_duration_ms) > tolerance_ms:
        raise MediaProbeError(
            f"duration mismatch for {path}: manifest declares {declared_duration_ms} ms "
            f"but the video stream is {measured} ms (tolerance {tolerance_ms} ms); "
            "regenerate the manifest with scripts/prepare_dataset.py"
        )
    return measured


__all__ = [
    "DURATION_TOLERANCE_MS",
    "MediaProbeError",
    "check_video_duration",
    "video_duration_ms",
]
