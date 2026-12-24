import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from videocap.media import (
    DURATION_TOLERANCE_MS,
    MediaProbeError,
    check_video_duration,
    video_duration_ms,
)


def _ok(stdout):
    return SimpleNamespace(returncode=0, stdout=stdout, stderr="")


def _document(streams=None, format_duration="12.345"):
    document = {"format": {}}
    if format_duration is not None:
        document["format"]["duration"] = format_duration
    if streams is not None:
        document["streams"] = streams
    return json.dumps(document)


def test_video_duration_prefers_the_video_stream(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return _ok(_document([{"codec_type": "video", "duration": "29.696363"}]))

    monkeypatch.setattr(subprocess, "run", run)

    assert video_duration_ms(Path("clip.mp4")) == 29_696
    assert commands[0][commands[0].index("-select_streams") + 1] == "v:0"


def test_video_duration_falls_back_to_container_duration(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: _ok(
            _document([{"codec_type": "video", "duration": "N/A"}], "4.5")
        ),
    )

    assert video_duration_ms(Path("clip.mp4")) == 4_500


def test_video_duration_falls_back_to_last_packet_and_ignores_bad_rows(monkeypatch):
    outputs = iter(
        (
            _document([{"codec_type": "video"}], None),
            "0.000000,0.033000\n29.663000,0.033000\nN/A,N/A\n",
        )
    )

    def run(command, **kwargs):
        return _ok(next(outputs))

    monkeypatch.setattr(subprocess, "run", run)

    assert video_duration_ms(Path("clip.mp4")) == 29_696


def test_video_probe_requires_a_video_stream(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: _ok(_document([])),
    )

    with pytest.raises(MediaProbeError, match="no video stream"):
        video_duration_ms(Path("clip.mp4"))


def test_video_probe_surfaces_ffprobe_failures_and_missing_binary(monkeypatch):
    def fail(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="moov atom not found\n")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(MediaProbeError, match="moov atom not found"):
        video_duration_ms(Path("broken.mp4"))

    def missing(command, **kwargs):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(MediaProbeError, match="ffprobe is not installed"):
        video_duration_ms(Path("clip.mp4"))


def test_check_video_duration_accepts_small_gaps_and_rejects_large_ones(monkeypatch):
    monkeypatch.setattr("videocap.media.video_duration_ms", lambda path: 10_000)

    assert check_video_duration(Path("clip.mp4"), 10_000) == 10_000
    assert check_video_duration(Path("clip.mp4"), 10_000 + DURATION_TOLERANCE_MS) == 10_000
    with pytest.raises(MediaProbeError, match="duration mismatch"):
        check_video_duration(Path("clip.mp4"), 10_000 + DURATION_TOLERANCE_MS + 1)
    assert check_video_duration(Path("clip.mp4"), 11_000, tolerance_ms=1_000) == 10_000
