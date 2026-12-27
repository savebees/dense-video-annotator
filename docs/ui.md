# Local web interface

`videocap ui` starts a local web workbench for annotation runs. There is no extra
dependency to install: the server is a small WSGI application and the page is plain HTML,
CSS and JavaScript shipped inside the package.

```bash
uv run videocap ui
# VideoCap UI running at http://127.0.0.1:8765 (press Ctrl+C to stop)
```

Options: `--host` (default `127.0.0.1`), `--port` (default `8765`), `--runs-root` (default
`runs`) and `--open` to launch the default browser. The interface binds to localhost only by
default; it has no authentication, so do not expose it to untrusted networks.

## What you can do

- **Runs** — every run directory in the runs root is listed as a card with progress, status,
  duration and failure count. The list refreshes while jobs run.
- **New run** — paste a manifest JSONL and a model config, optionally a split, base directory
  and run ID. The manifest is validated (unique IDs, existing files, `ffprobe` durations)
  before a background job starts. The config example is pre-filled; API keys still come from
  the environment variables named in it and never touch the browser.
- **Build manifest** — under the manifest box, list one local video path per line and the
  page calls `POST /api/manifest` (`scripts/create_manifest.py`) to produce a manifest with real
  durations.
- **Retry failed videos** — reruns the same run ID through the `--resume` path; completed
  videos are skipped.
- **Inspect a run** — a video list with done/failed status, an `<video>` player served with
  HTTP range support, a clickable event timeline that seeks the player, caption and event
  tabs, and a raw JSON view.
- **QA** — the QA tab lazily builds deterministic template and multiple-choice questions from
  the saved annotation when none exist yet; the "Generate" button does the whole run.
- **Export** — download the annotations as JSON or CSV.
- **Failures** — a failed video shows its stage, error type and message; the failures block
  lists them for the whole run.

## Same artifacts as the CLI

A UI job is a normal run directory. While it runs, `ui_job.json` and `input_manifest.jsonl`
(the manifest snapshot with absolute paths) live next to the standard files; nothing about
the annotation format changes. `videocap run ... --resume` and the Python API
(`videocap.run_status`) see the same run, and runs created from the CLI without a manifest
snapshot still appear in the list with their annotations.

The browser talks to a small JSON API:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/runs` | List runs with progress and job status. |
| `GET` | `/api/runs/{run_id}` | Summary, annotations, failures, stage states, media URLs and `qa_ready`. |
| `GET` | `/api/runs/{run_id}/media/{video_id}` | Source video bytes with HTTP `Range` support. |
| `GET` | `/api/runs/{run_id}/export?format=json\|csv` | Download annotations. |
| `POST` | `/api/runs/{run_id}/qa` | Build deterministic QA for every video in the run. |
| `GET` | `/api/videos/{video_id}/qa` | Cached QA record for one video. |
| `POST` | `/api/jobs` | Validate a manifest and start a background annotation run. |
| `GET` | `/api/jobs/{job_id}` | Job status and progress. |
| `POST` | `/api/jobs/resume` | Retry failed videos of a UI-created run. |
| `POST` | `/api/manifest` | Build manifest JSONL from explicit local video paths. |
| `POST` | `/api/config/validate` | Validate a config document and return the resolved one. |
| `GET` | `/api/config/defaults` | The example configuration. |

The same endpoints are usable from scripts when the UI is running; anything meant to be
installed as a product capability should call the Python API or CLI instead.
