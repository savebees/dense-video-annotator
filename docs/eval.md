# Evaluation

`videocap eval` compares candidate annotations with reviewed references and writes a deterministic
report. No model calls are made. This page lists the metrics, comparison modes, table formats and
the tokenizer switch.

```bash
uv run videocap eval annotations.jsonl references.jsonl --output report.json --split test
```

Candidate and reference records must share the same `video_id` set and `duration_ms`, and IDs must
be unique.

## Metrics

| Metric | Meaning | Direction |
| --- | --- | --- |
| `global_caption_f1` | Mean token F1 over the five caption dimensions. | higher is better |
| `caption_f1_by_dimension` | Token F1 per dimension (`short`, `main_object`, `background`, `camera`, `detailed`). | higher is better |
| `event_boundary_iou` | Greedy one-to-one matching by IoU, divided by `max(candidates, references)`. | higher is better |
| `event_caption_f1` | Token F1 of captions of matched event pairs, divided by the larger event count. | higher is better |
| `temporal_coverage` | Share of the video covered by candidate event intervals (overlaps merged). | higher is better |
| `temporal_coverage_delta` | Absolute difference between candidate and reference coverage. | lower is better |
| `consistency` | Precision of `detailed` caption tokens covered by event captions. | higher is better |
| `hallucination` | 1 − precision of all candidate tokens against all reference text. | lower is better |

A record is `accepted` when every threshold holds (`>=` for higher-is-better metrics, `<=` for
`temporal_coverage_delta` and `hallucination`). Defaults live in `DEFAULT_THRESHOLDS`.

The single-reference report (`videocap-eval/v0.1`) holds per-video records plus macro averages,
including `caption_f1_by_dimension.<dim>` entries in `aggregate`, and the tokenizer used.

## CJK tokenization

`--tokenizer` controls how CJK text is counted for all F1 and precision metrics:

- `cjk_char` (default) — every CJK character is a token; Latin words stay whole words. Keeps
  scores comparable with earlier reports.
- `cjk_bigram` — overlapping character pairs inside CJK runs (one-character runs stay single
  characters), so word order affects scores: `"走进"` and `"出进"` share fewer tokens than under
  character counts.

The chosen tokenizer is stored in each report.

## Compare several references

```bash
uv run videocap eval annotations.jsonl expert_a=a.jsonl expert_b=b.jsonl \
  --output comparison.json --split test
```

Each reference is a named `NAME=PATH` argument. Every reference must cover the same `video_id` set.
The report (`videocap-eval/v0.2`) contains per-reference aggregates and records, a per-video matrix
with the dimension scores, and a `comparison` entry per metric:

```json
"accepted_rate": {"direction": "higher_is_better", "values": {"expert_a": 1.0, "expert_b": 0.5}, "best_value": 1.0, "best_references": ["expert_a"], "winner": "expert_a"}
```

When references tie, `winner` is `null` and `best_references` lists all tied names.

## Table output

```bash
uv run videocap eval annotations.jsonl references.jsonl --output report.csv --format csv
uv run videocap eval annotations.jsonl expert_a=a.jsonl expert_b=b.jsonl \
  --output comparison.md --format markdown
```

CSV rows carry `kind` (`video`, `aggregate` or `reference`), `name`, `video_id`, `accepted`, every
metric and the five `caption_f1_<dimension>` columns. Markdown prints a headline table plus a
per-dimension caption-F1 section (and, for multiple references, a dimension × reference table with
the best reference per dimension). Use JSON when you need the lossless report.

## Splits

If neither the CLI `--split` nor the records carry a split, the report says `unspecified`. A single
unique split present on all records is used automatically; explicit `--split` always wins.

## Dataset evaluation summary

```bash
uv run videocap eval-report report-nightly.json report-morning.json --output eval-summary.json
uv run videocap eval-report reports/ --output eval-summary.md --format markdown
```

Aggregates one or more `videocap-eval/v0.1`/`v0.2` JSON reports: totals for runs/videos/accepted and per-metric dataset mean/min/max, with every run's aggregates and source path preserved in `records`.

## Factuality metrics

Pass `--factuality qa.jsonl.factuality.jsonl` (or a QA report JSON with per-video `factuality`) to
`videocap eval` to add `factuality_f1` (supported / all verdicts) and `contradiction_rate`
(contradicted / all verdicts) to per-video records and aggregates. They are opt-in: without the
flag, reports and acceptance thresholds are unchanged. Add explicit thresholds such as
`{"factuality_f1": 0.8, "contradiction_rate": 0.1}` via the Python API when you want them to
affect `accepted`. The same facts are aggregated in `videocap qa-report` under `factuality`.
