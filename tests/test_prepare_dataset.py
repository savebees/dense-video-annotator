import json
from pathlib import Path
from types import SimpleNamespace

from scripts import prepare_dataset
from videocap.dataset import load_manifest


def _probe_stdout(*, stream_duration="29.696363", format_duration="29.696363"):
    return json.dumps(
        {
            "streams": [{"codec_type": "video", "duration": stream_duration}],
            "format": {"duration": format_duration},
        }
    )


def test_duration_uses_the_video_stream(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=_probe_stdout(), stderr="")

    import videocap.media as media

    monkeypatch.setattr(media.subprocess, "run", run)

    assert prepare_dataset.video_duration_ms(Path("clip.mp4")) == 29_696
    assert commands[0][commands[0].index("-select_streams") + 1] == "v:0"
    assert "duration" in commands[0][commands[0].index("-show_entries") + 1]


def test_duration_uses_the_last_packet_when_header_durations_are_missing(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "packet=pts_time,duration_time" in command:
            return SimpleNamespace(
                returncode=0, stdout="0.000000,0.033000\n29.663000,0.033000\n", stderr=""
            )
        return SimpleNamespace(
            returncode=0,
            stdout=_probe_stdout(stream_duration="N/A", format_duration=None),
            stderr="",
        )

    import videocap.media as media

    monkeypatch.setattr(media.subprocess, "run", run)

    assert prepare_dataset.video_duration_ms(Path("clip.mp4")) == 29_696
    assert len(calls) == 2


def test_prepare_dataset_builds_a_valid_recursive_manifest(tmp_path, monkeypatch):
    video_dir = tmp_path / "videos"
    nested = video_dir / "nested"
    nested.mkdir(parents=True)
    (video_dir / "first.mp4").write_bytes(b"video")
    (nested / "second.mov").write_bytes(b"video")
    (video_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    output = tmp_path / "videos.jsonl"
    monkeypatch.setattr(prepare_dataset, "video_duration_ms", lambda path: 9_000)

    count = prepare_dataset.prepare_dataset(video_dir, output)
    samples = load_manifest(output)

    assert count == 2
    assert [sample.video_id for sample in samples] == ["first", "nested__second"]
    assert [sample.duration_ms for sample in samples] == [9_000, 9_000]
