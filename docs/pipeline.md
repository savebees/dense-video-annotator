# Pipeline and outputs

This page describes what `videocap run` does, the files it leaves behind, and how to inspect or
resume a batch. For flags and every config key see [reference.md](reference.md).

## Stages

Each video goes through six stages, all under the same `VideoCap.process` call.

| # | Stage id | Model | What happens |
| --- | --- | --- | --- |
| 1 | `planning` | — | Video is cut into overlapping processing windows (default 24 s, 2 s overlap) with 8 evidence timestamps per window. |
| 2 | `window_caption` | VLM | Each window gets `short`, `main_object`, `background`, `camera`, `detailed` captions from its sampled frames. |
| 3 | `event_proposal` | LLM | The ordered window captions become event blocks; each event selects consecutive windows and a concise short caption. |
| 4 | `boundary_review` | VLM | The event's candidate range is reviewed in two passes: sparse 1 fps frames pick a coarse start/end, then dense frames around both boundaries refine them. Timestamps must be chosen from supplied frames. |
| 5 | `event_caption` | VLM | A uniformly sampled sequence inside the final interval becomes one factual caption. |
| 6 | `global_caption` | LLM | Window and event documents are synthesized into five video-level captions. |

An event the coarse review marks `STATUS: INCONSISTENT` is recorded as rejected and skipped; the
remaining events still flow through captions and global synthesis. If every proposed event is
rejected, the video fails at `boundary_review` instead of producing an empty annotation.

## Run directory

```text
runs/<run-id>/
├── manifest.json            # run id, dataset manifest sha256, config sha256, git state
├── config.json              # resolved config, never contains API keys
├── annotations.jsonl        # successful records in manifest order
├── failures.jsonl           # failed videos: stage, error_type, message
├── summary.json             # counts, duration, failures by stage and error type
├── attempts/<video_id>__<timestamp>/   # earlier failed stage directory from --resume
└── stages/<video_id>/
    ├── processing_windows.jsonl
    ├── window_captions.jsonl
    ├── event_proposals.jsonl
    ├── rejected_events.jsonl
    ├── event_boundaries.jsonl
    ├── event_captions.jsonl
    ├── global_caption.json
    └── failure.json         # only when the video failed
```

`annotations.jsonl` and `failures.jsonl` are rewritten after every video, so an interrupted batch
never loses finished work. Stage files are written as each stage completes, which makes a failed
video easy to inspect.

## Final annotation record

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "split": "test",
  "captions": {
    "short": "...",
    "main_object": "...",
    "background": "...",
    "camera": "...",
    "detailed": "..."
  },
  "events": [
    {
      "event_id": "event_0000",
      "start_ms": 0,
      "end_ms": 7000,
      "evidence_frames_ms": [1000, 6000],
      "caption": "..."
    }
  ]
}
```

- `split` is optional and present when the manifest record carried `metadata.split` or the run
  was given `--split`.
- `evidence_frames_ms` is `[start_ms, end_ms]`, not the sampled caption frames (those are kept in
  `event_captions.jsonl` as `caption_frames_ms`).
- Event intervals are half-open: `[start_ms, end_ms)`.

The JSON Schema is bundled in `videocap/schemas/videocap.schema.json`; `videocap.schema.validate_record`
applies it before a record is written.

## Failures

`failures.jsonl` entries look like this:

```json
{"video_id": "clip", "stage": "boundary_review", "error_type": "ValueError", "message": "no event proposals survived visual boundary review"}
```

`stage` is the pipeline stage that raised. Exceptions thrown before a stage (unexpected errors)
use `"unknown"`. After a run the same breakdown is printed to stderr and stored in `summary.json`:

```json
{
  "run_id": "my-run",
  "videos": 3,
  "succeeded": 2,
  "failed": 1,
  "duration_sec": 12.34,
  "failures": {"by_stage": {"boundary_review": 1}, "by_error_type": {"ValueError": 1}}
}
```

## Resume and retries

- **`run --resume`** requires the same `--run-id`. The original manifest file and resolved config
  must hash the same; changed dataset means a new run, changed config means a new run.
- Videos already in `annotations.jsonl` are loaded and skipped; all others are retried. When a
  retried video already has a stage directory, it is moved to `attempts/` first.
- **Provider errors** (`timeout_sec`, `max_retries`) are handled per request by the OpenAI client.
- **Format errors** are retried up to `max_parse_retries` times with the validation error appended
  to the conversation. Replies truncated by `max_tokens` are not retried; the error names the
  effective limit instead.

## QA and evaluation

`videocap qa` and `videocap eval` are described in [qa.md](qa.md) and [eval.md](eval.md). They read
the final `annotations.jsonl`, so they do not need the stage directory.
