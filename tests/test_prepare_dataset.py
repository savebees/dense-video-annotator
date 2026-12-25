import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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


def test_split_by_dir_writes_one_manifest_per_first_level_directory(tmp_path, monkeypatch):
    video_dir = tmp_path / "videos"
    (video_dir / "train" / "nested").mkdir(parents=True)
    (video_dir / "test").mkdir(parents=True)
    (video_dir / "train" / "a.mp4").write_bytes(b"video")
    (video_dir / "train" / "nested" / "b.mp4").write_bytes(b"video")
    (video_dir / "test" / "c.mp4").write_bytes(b"video")
    monkeypatch.setattr(prepare_dataset, "video_duration_ms", lambda path: 1_000)
    output_dir = tmp_path / "manifests"

    counts = prepare_dataset.prepare_split_dataset(video_dir, output_dir)

    assert counts == {"train": 2, "test": 1}
    train = load_manifest(output_dir / "train.jsonl")
    test = load_manifest(output_dir / "test.jsonl")
    assert [sample.video_id for sample in train] == ["train__a", "train__nested__b"]
    assert [sample.metadata["split"] for sample in train] == ["train", "train"]
    assert [sample.metadata["split"] for sample in test] == ["test"]
    rows = [json.loads(line) for line in (output_dir / "train.jsonl").read_text().splitlines()]
    assert rows[0]["video_path"] == "../videos/train/a.mp4"


def test_split_by_dir_rejects_videos_outside_a_split_directory_and_unsafe_names(
    tmp_path, monkeypatch
):
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "loose.mp4").write_bytes(b"video")
    with pytest.raises(ValueError, match="not inside a split directory"):
        prepare_dataset.prepare_split_dataset(video_dir, tmp_path / "out")

    (video_dir / "loose.mp4").unlink()
    bad = video_dir / "a b"
    bad.mkdir()
    (bad / "clip.mp4").write_bytes(b"video")
    with pytest.raises(ValueError, match="not a plain name"):
        prepare_dataset.prepare_split_dataset(video_dir, tmp_path / "out")


def test_split_by_dir_cli_writes_named_manifests(tmp_path, monkeypatch, capsys):
    video_dir = tmp_path / "videos"
    (video_dir / "train").mkdir(parents=True)
    (video_dir / "dev").mkdir(parents=True)
    (video_dir / "train" / "a.mp4").write_bytes(b"video")
    (video_dir / "dev" / "b.mp4").write_bytes(b"video")
    monkeypatch.setattr(prepare_dataset, "video_duration_ms", lambda path: 2_000)
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_dataset.py", str(video_dir), "--output", str(tmp_path / "out"), "--split-by-dir"],
    )
    assert prepare_dataset.main() == 0
    out = capsys.readouterr().out
    assert "Wrote 1 videos to" in out and "train.jsonl" in out and "dev.jsonl" in out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["dev.jsonl", "train.jsonl"]
