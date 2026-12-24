import json

import pytest

from videocap.dataset import load_manifest, manifest_sha256


def test_manifest_resolves_relative_video_paths(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "video_id": "demo",
                "video_path": "video.mp4",
                "duration_ms": 2_000,
                "metadata": {"split": "demo"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    sample = load_manifest(manifest)[0]

    assert sample.video_path == video.resolve()
    assert sample.metadata == {"split": "demo"}
    assert len(manifest_sha256(manifest)) == 64


def test_manifest_rejects_duplicate_video_ids(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    record = {"video_id": "same", "video_path": "video.mp4", "duration_ms": 1_000}
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate video_id"):
        load_manifest(manifest)


def test_manifest_rejects_video_ids_that_escape_the_stage_directory(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "../outside", "video_path": "video.mp4", "duration_ms": 1000})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="directory name"):
        load_manifest(manifest)


def _manifest(tmp_path, duration_ms=2_000):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"video_id": "demo", "video_path": "video.mp4", "duration_ms": duration_ms})
        + "\n",
        encoding="utf-8",
    )
    return manifest


def test_manifest_skips_duration_probing_by_default(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path)
    calls = []
    monkeypatch.setattr(
        "videocap.media.video_duration_ms", lambda path: calls.append(path) or 2_000
    )

    load_manifest(manifest)

    assert calls == []


def test_manifest_verifies_durations_when_requested(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path)
    calls = []
    monkeypatch.setattr(
        "videocap.media.video_duration_ms",
        lambda path: calls.append(path) or 2_100,
    )

    samples = load_manifest(manifest, verify_durations=True)

    assert samples[0].duration_ms == 2_000
    assert calls == [tmp_path / "video.mp4"]


def test_manifest_reports_the_offending_video_when_duration_is_wrong(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, duration_ms=30_000)
    monkeypatch.setattr("videocap.media.video_duration_ms", lambda path: 2_500)

    with pytest.raises(ValueError, match="30000.*2500"):
        load_manifest(manifest, verify_durations=True)


def test_manifest_honours_custom_duration_tolerance(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, duration_ms=2_000)
    monkeypatch.setattr("videocap.media.video_duration_ms", lambda path: 2_600)

    with pytest.raises(ValueError, match="duration mismatch"):
        load_manifest(manifest, verify_durations=True, duration_tolerance_ms=500)
    assert load_manifest(manifest, verify_durations=True, duration_tolerance_ms=600)


def test_manifest_duration_error_keeps_media_context_outside_record_parsing(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, duration_ms=30_000)
    monkeypatch.setattr("videocap.media.video_duration_ms", lambda path: 1_000)

    with pytest.raises(ValueError, match="duration mismatch for .*video.mp4") as info:
        load_manifest(manifest, verify_durations=True)
    assert "invalid manifest record" not in str(info.value)
