import json

import pytest
from test_ui import _make_run, _record, _wsgi_call

from videocap.cli import main
from videocap.revisions import (
    diff_records,
    render_diff_text,
    render_history_markdown,
    revision_history,
    run_history,
    video_diff,
)
from videocap.ui import AppState, _make_wsgi


def _edited(caption="Edited caption.", start=100, end=900, event_caption="Edited event."):
    return {
        "captions": {
            **{
                n: "Original caption."
                for n in ("short", "main_object", "background", "camera", "detailed")
            },
            "short": caption,
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": start,
                "end_ms": end,
                "evidence_frames_ms": [100, 899],
                "caption": event_caption,
            }
        ],
    }


def test_diff_records_aligns_caption_fields_and_event_ids():
    before = _record("demo", "Original caption.")
    after = {**before, **_edited()}
    delta = diff_records(before, after, from_revision=0, to_revision=1)
    assert set(delta["captions"]) == {"short"}
    assert delta["captions"]["short"] == {"before": "Original caption.", "after": "Edited caption."}
    assert delta["events"]["added"] == [] and delta["events"]["removed"] == []
    assert len(delta["events"]["changed"]) == 1
    changed = delta["events"]["changed"][0]
    assert changed["event_id"] == "event_0000"
    assert set(changed["fields"]) == {"start_ms", "end_ms", "evidence_frames_ms", "caption"}
    assert changed["fields"]["start_ms"] == {"before": 0, "after": 100}
    # Reordering alone is not a change; event alignment follows event_id.
    reordered = {**after, "events": list(reversed(after["events"]))}
    assert diff_records(after, reordered, from_revision=1, to_revision=2)["events"]["changed"] == []
    # Added and removed events are reported explicitly, not paired by position.
    extra = {
        **after,
        "events": [*after["events"], {**after["events"][0], "event_id": "event_0001"}],
    }
    added = diff_records(after, extra, from_revision=1, to_revision=2)
    assert [e["event_id"] for e in added["events"]["added"]] == ["event_0001"]
    assert added["events"]["removed"] == []


def test_diff_records_rejects_duplicate_event_ids():
    record = _record("demo", "Original caption.")
    bad = {**record, "events": [record["events"][0], record["events"][0]]}
    with pytest.raises(ValueError, match="unique"):
        diff_records(record, bad, from_revision=0, to_revision=1)


def test_revision_history_and_diff_after_two_revisions(tmp_path):
    run = tmp_path / "run1"
    _make_run(tmp_path, "run1", annotations=[_record("demo", "Original caption.")])
    browser = AppState(tmp_path).browser
    browser.save_revision(
        "run1", {**browser.effective_annotations("run1")[0][0], **_edited()}, expected_revision=0
    )
    second = _edited(caption="Second caption.", end=850, event_caption="Second event.")
    browser.save_revision(
        "run1", {**browser.effective_annotations("run1")[0][0], **second}, expected_revision=1
    )
    history = revision_history(run, "demo")
    assert [entry["revision"] for entry in history["history"]] == [1, 2]
    assert history["history"][1]["changes"] == [
        "caption:short",
        "event:event_0000:end_ms",
        "event:event_0000:caption",
    ]
    assert history["current"]["captions"]["short"] == "Second caption."
    diff = video_diff(run, "demo", 2)
    assert diff["from_revision"] == 1 and diff["to_revision"] == 2
    assert "start_ms" not in diff["events"]["changed"][0]["fields"]
    assert "end_ms" in diff["events"]["changed"][0]["fields"]
    first = video_diff(run, "demo", 1, from_revision=0)
    assert first["from_revision"] == 0 and "start_ms" in first["events"]["changed"][0]["fields"]
    original = video_diff(run, "demo", 2, from_revision=0)
    assert original["captions"]["short"]["before"] == "Original caption."
    assert "r0 → r1" in render_diff_text(first)
    with pytest.raises(KeyError):
        video_diff(run, "demo", 3)
    with pytest.raises(ValueError):
        video_diff(run, "demo", 1, from_revision=2)
    assert "r2" in render_history_markdown(run_history(run))


def test_history_api_keeps_legacy_key_and_exposes_timeline_and_diffs(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original caption.")])
    app = _make_wsgi(AppState(root))
    body = _edited()
    assert _wsgi_call(app, "PUT", "/api/runs/r1/videos/demo/revisions", body)[0] == 200
    status, _, raw = _wsgi_call(app, "GET", "/api/runs/r1/revisions")
    data = json.loads(raw)
    assert status == 200 and data["revisions"]["demo"]["revision"] == 1
    assert data["history"]["videos"][0]["history"][0]["changes"][0] == "caption:short"
    status, _, raw = _wsgi_call(app, "GET", "/api/runs/r1/videos/demo/revisions/1/diff")
    assert status == 200 and json.loads(raw)["to_revision"] == 1
    assert json.loads(raw)["events"]["changed"][0]["event_id"] == "event_0000"
    # 404 for unknown video/revision, 400 for a malformed base.
    assert _wsgi_call(app, "GET", "/api/runs/r1/videos/nope/revisions/1/diff")[0] == 404
    assert _wsgi_call(app, "GET", "/api/runs/r1/videos/demo/revisions/9/diff")[0] == 404
    assert _wsgi_call(app, "GET", "/api/runs/r1/videos/demo/revisions/1/diff?from=x")[0] == 400
    # Export carries revision metadata alongside effective annotations.
    exported = json.loads(_wsgi_call(app, "GET", "/api/runs/r1/export?format=json")[2])
    assert exported["revisions"]["demo"]["revision"] == 1
    assert exported["annotations"][0]["captions"]["short"] == "Edited caption."
    csv_text = _wsgi_call(app, "GET", "/api/runs/r1/export?format=csv")[2].decode()
    assert csv_text.splitlines()[0].endswith(",revision")
    assert csv_text.splitlines()[1].endswith(",1")


def test_cli_revisions_outputs_history_and_diff(tmp_path, capsys):
    root = tmp_path / "runs"
    _make_run(root, "r1", annotations=[_record("demo", "Original caption.")])
    browser = AppState(root).browser
    record = {**browser.effective_annotations("r1")[0][0], **_edited()}
    browser.save_revision("r1", record, expected_revision=0)
    assert main(["revisions", "--run", "r1", "--runs-root", str(root), "--video", "demo"]) == 0
    out = capsys.readouterr().out
    assert "r1" in out and "caption:short" in out
    assert (
        main(
            [
                "revisions",
                "--run",
                str(root / "r1"),
                "--video",
                "demo",
                "--revision",
                "1",
                "--format",
                "json",
            ]
        )
        == 0
    )
    delta = json.loads(capsys.readouterr().out)
    assert delta["to_revision"] == 1 and "events" in delta
    output = tmp_path / "history.md"
    assert (
        main(
            [
                "revisions",
                "--run",
                str(root / "r1"),
                "--format",
                "markdown",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert "Revision history" in output.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="--revision requires --video"):
        main(["revisions", "--run", str(root / "r1"), "--revision", "1"])
