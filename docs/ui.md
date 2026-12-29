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
  the saved annotation when none exist yet. The QA tab toolbar can also start an **LLM QA job**
  for the whole run (`--config`-equivalent config is taken from the config JSON box; prompts stay
  the same), with an optional **LLM review** pass when "Generate LLM QA + review" is used. The
  question count is configurable per run. The tab shows the latest job status and the review
  report totals, including `rejected_total` and verdict counts by model. QA is cached per run
  under `_qa/<run_id>/<video_id>.json` with a `source_sha256` of the annotation record: other
  runs and re-annotated videos never read a stale record.
- **Live updates** — the page opens a Server-Sent Events stream (`/api/events`). When a run is
  queued/running (or a job finishes) cards, the selected run and its stats update without a
  manual refresh; a visible run whose job state changed is refreshed automatically.
- **Export** — download the annotations as JSON or CSV.
- **Failures** — a failed video shows its stage, error type and message; the failures block
  lists them for the whole run.

## Same artifacts as the CLI

A UI job is a normal run directory. While it runs, `ui_job.json` and `input_manifest.jsonl`
(the manifest snapshot with absolute paths) live next to the standard files; nothing about
the annotation format changes. `videocap run ... --resume` and the Python API
(`videocap.run_status`) see the same run, and runs created from the CLI without a manifest
snapshot still appear in the list with their annotations.

### Progress, cancellation and resume

Each running annotation writes `progress.json` into its run directory whenever a pipeline stage
changes: `phase`, `stage` (for example `window_caption`, `boundary_review`, `event_caption`),
`current_video`, `stage_details` (`done`/`total` for per-event stages), `videos`, `succeeded`,
`failed`. Card and detail progress include this document. A running or queued job shows a
**Cancel** button; cancellation is cooperative (the current in-flight model call finishes, then
no further videos or stages are started), writes `"interrupted": true` to the summary, and the
job status becomes `cancelled`. The run stays resumable: **Continue interrupted run / Retry
failed videos** restarts the same run through `--resume`. Restarting the UI server marks
unfinished jobs as `interrupted`; their runs remain resumable.

### QA job reports and configuration

LLM QA jobs keep reports apart from deterministic QA: every reviewed run writes
`qa_reports/qa-report__<review-config-hash>__g<questions>.json`, plus `latest.json`; an
unreviewed job writes `latest.none.json`. `qa-status` and `/qa-report` always follow whichever
pointer is newest, so an unreviewed rerun never exposes an older review as if it belonged to
the new run. Older report files remain on disk for audit.

The New run config example comes from a package-bundled default (`videocap/default_config.json`)
unless the server was started with `videocap ui --config <file>`; it no longer depends on the
current working directory. `GET /api/config/source` reports which source is active.

### Human revisions

The video editor (**Edit captions / events**) saves a revision through
`PUT /api/runs/{run_id}/videos/{video_id}/revisions` with `captions` and `events`. Revisions
append to `revisions.jsonl` with a revision number and the SHA-256 of the original annotation;
`annotations.jsonl` is never changed. `GET /api/runs/{run_id}` returns both the effective
(revised) records and `annotations_original`, exports and QA use the effective records, and the
UI marks revised videos with a revision tag. History: `GET /api/runs/{run_id}/revisions`.

The browser talks to a small JSON API:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/runs` | List runs with progress and job status. |
| `GET` | `/api/runs/{run_id}` | Summary, annotations, failures, stage states, media URLs and `qa_ready`. |
| `GET` | `/api/runs/{run_id}/media/{video_id}` | Source video bytes with HTTP `Range` support. |
| `GET` | `/api/runs/{run_id}/export?format=json\|csv` | Download annotations. |
| `POST` | `/api/runs/{run_id}/qa` | Build deterministic QA for every video in the run (scope: `_qa/<run_id>`). |
| `GET` | `/api/videos/{video_id}/qa?run_id=…` | Cached QA record for one video in that run; stale caches 404. |
| `GET` | `/api/runs/{run_id}/qa-status` | Latest QA job, report availability and rejected totals. |
| `GET` | `/api/runs/{run_id}/qa-report` | Saved `qa-report.json` including `review_summary`. |
| `POST` | `/api/runs/{run_id}/qa-job` | Start a background LLM QA generation/review job (body: `config`, `generated_questions`, optional `review_config`, `include_choices`). |
| `GET` | `/api/events` | Server-Sent Events (`event: update`) with run list, live job status and a heartbeat. |
| `POST` | `/api/jobs` | Validate a manifest and start a background annotation run. |
| `GET` | `/api/jobs/{job_id}` | Job status and progress. |
| `POST` | `/api/jobs/resume` | Retry failed videos of a UI-created run. |
| `POST` | `/api/jobs/{job_id}/cancel` | Request cancellation of a queued/running job. |
| `GET` | `/api/runs/{run_id}/revisions` | Effective annotations' revision records. |
| `PUT` | `/api/runs/{run_id}/videos/{video_id}/revisions` | Append a human revision (`captions`/`events`); original stays untouched. |
| `GET` | `/api/config/source` | Which default config source the UI is using. |
| `POST` | `/api/manifest` | Build manifest JSONL from explicit local video paths. |
| `POST` | `/api/config/validate` | Validate a config document and return the resolved one. |
| `GET` | `/api/config/defaults` | The example configuration. |

The same endpoints are usable from scripts when the UI is running; anything meant to be
installed as a product capability should call the Python API or CLI instead.
