# QA generation and review

`videocap qa` turns annotation records into grounded QA examples and can optionally ask an LLM to
write additional short answers and review every exported answer. This page covers flags, record
fields, filtering rules, resume behaviour and reports.

## Generate

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --split train
```

Every input annotation produces one QA record (`schema_version: videocap-qa/v0.1`). Three example
families are built:

- **Template questions** — five global questions taken from the five caption dimensions, plus
  `event_understanding` ("what happens from A ms to B ms") and `temporal_grounding` ("when does
  this event occur") per event.
- **Multiple-choice grounding** (`temporal_grounding_choice`) — one item per event; distractors are
  other start/end pairs taken from the video's own event boundaries. Disable with `--no-choices`.
- **LLM short answers** (optional) — add `--config` and `--generated-questions N`.

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --config configs/videocap.json --generated-questions 4
```

Every record validates before it is written: event IDs must exist and evidence frames must lie
inside a cited event (`provenance.event_ids`, `provenance.evidence_frames_ms`).

## Filtering generated items

An LLM reply is parsed as a JSON array. Items are rejected individually — the rest of a usable
batch is kept — when:

| Category | Rule |
| --- | --- |
| `weak_grounding` | Token F1 between answer and its cited event captions is below `QA_ANSWER_F1_MIN` (0.5). |
| `template_question` | Question duplicates a temporal template question ("what happens from ..."). |
| `duplicate_question` | Question repeats one already accepted in this video. |
| `invalid_shape` | Missing fields, unsupported `task`, unknown event ID or out-of-range evidence frame. |

Dropped items are saved under the record's optional `rejected` list:

```json
"rejected": [{"index": 1, "category": "weak_grounding", "reason": "answer not supported by cited events: token F1 0.00 < 0.50"}]
```

After a batch with drops, one refinement request asks for exactly the missing number of
replacements, avoiding accepted questions; that repeats up to `max_parse_retries` rounds. A reply
that is not a valid JSON array or yields no usable item is sent back to the model with the error as
feedback before the video fails. The grounding check is lexical, not semantic.

## Resumable runs

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --output-root qa_runs --run-id train-qa

# retry failed or interrupted videos
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --output-root qa_runs --run-id train-qa --resume
```

- Progress is written to `qa_runs/<run-id>/qa.jsonl` after every video; the `--output` file is
  refreshed too.
- `--resume` checks that the input annotations, options and model settings hashed at start still
  match, skips completed videos and retries the rest.
- `--max-batch-failures N` stops after N consecutive failed videos; finished videos stay saved.
- Ctrl-C during a video writes `"interrupted": true` to `summary.json` and prints how to resume.
- Mixed `split` values in the input are refused unless `--split` is passed explicitly.

The run directory contains `run.json`, `qa.jsonl`, `failures.jsonl`, `summary.json` and, when
review is enabled, `review/<video_id>.json`.

## Quality report

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --report qa-report.json
```

```json
{
  "schema_version": "videocap-qa-report/v0.1",
  "videos": [
    {
      "video_id": "demo",
      "split": "train",
      "examples": 12,
      "answer_grounding_f1": {"demo__event_0000__grounding": 0.41},
      "duplicate_questions": [],
      "rejected_total": 2,
      "rejected_by_reason": {"weak_grounding": 1, "template_question": 1}
    }
  ]
}
```

`answer_grounding_f1` is per example: token F1 of the answer against the captions of the cited
events. Template questions against short global captions score low by construction; the score is a
flag for review, not a pass mark for every item.

## LLM answer review

Pass a second model config and a report path:

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --report qa-report.json \
  --review-config configs/videocap.json
```

All pending answers of one video are sent in one request. Each gets a verdict — `supported`,
`unsupported` or `uncertain` — and a one-sentence reason, judged only against the captions of its
cited events. Verdicts never change or remove QA records; they live in the report:

```json
{
  "videos": [{
    "video_id": "demo",
    "reviews": {
      "demo__event_0001__grounding": {"verdict": "supported", "reason": "Matches the event caption.", "model": "review-model"}
    }
  }],
  "review_summary": {
    "by_video": {"demo": {"supported": 1, "unsupported": 0, "uncertain": 0}},
    "by_model": {"review-model": {"supported": 1, "unsupported": 0, "uncertain": 0}}
  }
}
```

Verdicts are checkpointed per `qa_id` in `review/<video_id>.json`; after a failure or interruption
`--resume` sends only the answers that still lack a verdict, and a run resumed with a different
reviewer model is rejected.

### Dataset QA report across runs

```bash
uv run videocap qa-report runs/nightly runs/morning --output qa-summary.json
```

Each run directory uses its latest `qa-report.json` (or the report selected by `qa_reports/latest*.json` pointers); explicit report JSON files are also accepted. The summary includes run/video/example counts, rejected totals and reasons, grounding F1 mean/min, LLM review verdicts overall and per model, and per-run records. Duplicate QA examples are rejected rather than silently double-counted. Use `--format markdown` or `csv` for a quick table; the web UI button **Dataset QA report** exposes the same aggregate over runs.

### Factuality: sentence-claim verdicts

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --report qa-report.json \
  --factuality-config configs/videocap.json
```

Each QA example is checked against **only the captions of its cited events** and receives a
`supported`, `contradicted`, or `unverifiable` verdict with a reason. Verdicts are evidence-relative
predictions from the reviewer model, not ground-truth labels; they never filter or rewrite QA
examples. Per-video verdicts are checkpointed under the QA run's `factuality/` directory and written
next to the QA output as `qa.jsonl.factuality.jsonl` (schema `videocap-factuality/v0.1`). Every
verdict includes the cited captions and an `evidence_sha256`, so a later annotation edit can be
detected as stale.
