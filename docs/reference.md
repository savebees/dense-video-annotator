# Reference

Data rules, manifests and the complete command-line surface.

## Dataset preparation

Generate a manifest from a video directory with the helper script; it scans recursively and reads
each duration with `ffprobe`:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output videos.jsonl
```

Each UTF-8 JSONL line is one video:

```json
{"video_id":"video_001","video_path":"videos/video_001.mp4","duration_ms":68320}
{"video_id":"video_002","video_path":"videos/video_002.mp4","duration_ms":124500}
```

Rules:

- Relative `video_path` values resolve from the manifest's own directory.
- `video_id` is derived from the relative path with `/` replaced by `__` and the suffix removed.
- Every `video_id` must be unique, every file must exist, and `duration_ms` is in milliseconds.
- When a video stream has no header duration, the end of its last packet is used.

### Reproducible splits

Put videos under first-level directories such as `train/`, `dev/` and `test/`, then pass
`--split-by-dir` with an output directory:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output manifests --split-by-dir
```

- Writes one manifest per split: `manifests/train.jsonl`, `manifests/test.jsonl`, ...
- Adds `"metadata": {"split": "<directory>"}` to each record.
- Rejects videos placed directly in the root and split directory names that are not plain names
  (letters, digits, `.`, `_`, `-`).

`videocap run` copies a record's `metadata.split` into its annotation record; `--split NAME` tags an
untagged manifest at run time. `qa` and `eval` then read the split from the records when their
`--split` is omitted.

## CLI reference

### `videocap run`

```text
videocap run MANIFEST --config CONFIG [--output-root runs] [--run-id ID]
              [--resume] [--split NAME]
```

| Flag | Meaning |
| --- | --- |
| `manifest` | JSONL manifest of videos. |
| `--config` | Model and pipeline config, required. |
| `--output-root` | Directory that holds run directories (default `runs`). |
| `--run-id` | Explicit run directory name; required with `--resume`. |
| `--resume` | Reuse a run after verifying the manifest and config hashes. |
| `--split NAME` | Tag every sample with a split label; cannot be combined with `--resume`. |

Before any model client is created, every video is probed with `ffprobe`; a manifest `duration_ms`
that differs from the video stream duration by more than 500 ms stops the run. See
[pipeline.md](pipeline.md) for stages, files and resume semantics.

### `videocap eval`

```text
videocap eval CANDIDATES REFERENCE [REFERENCE ...] --output REPORT
              [--split NAME] [--format json|csv|markdown]
              [--tokenizer cjk_char|cjk_bigram]
```

`REFERENCE` is a path (name from the file stem) or `NAME=PATH`. One reference produces the
`v0.1` report; several produce the multi-reference `v0.2` report. See [eval.md](eval.md).

### `videocap qa`

#### QA generation

```text
videocap qa ANNOTATIONS --output QA_JSONL [--split NAME] [--no-choices]
              [--config CONFIG] [--generated-questions N]
              [--report REPORT] [--output-root qa_runs] [--run-id ID] [--resume]
              [--review-config CONFIG] [--max-batch-failures N]
```

| Flag | Meaning |
| --- | --- |
| `--no-choices` | Omit deterministic temporal-grounding multiple-choice items. |
| `--config` | LLM config for generated short answers. |
| `--generated-questions` | Number of generated items requested per video (default 4). |
| `--report` | Path for the QA quality report. |
| `--output-root` | Directory holding QA run checkpoints (default `qa_runs`). |
| `--run-id`, `--resume` | Continue a QA run, skipping completed videos. |
| `--review-config` | Model config used to review every exported answer; requires `--report`. |
| `--max-batch-failures` | Stop after this many consecutive failed videos. |

See [qa.md](qa.md) for filtering, review verdicts and report fields.

### Dataset summaries: `videocap qa-report` and `videocap eval-report`

```text
videocap qa-report RUN_OR_REPORT [...] --output PATH [--format json|markdown|csv]
videocap eval-report REPORT_OR_DIR [...] --output PATH [--format json|markdown|csv]
```

`qa-report` aggregates QA quality and LLM review verdicts across run directories (each run
contributes its latest selected `qa-report.json`) or explicit QA report JSON files. It reports
run/video/example totals, rejected counts by reason, answer-grounding F1 mean/min, verdicts
overall and by model, and per-run/per-video records. Duplicate QA examples are refused rather than
double-counted. `eval-report` combines evaluation JSON reports across runs (both `v0.1` single and
`v0.2` multi-reference reports; per-run aggregates are preserved). JSON is lossless; Markdown and
CSV are convenience views. The web UI also exposes the same aggregate for all runs via the
"Dataset QA report" button and `GET /api/qa-summary`.

### Revision history: `videocap revisions`

```text
videocap revisions --run RUN_DIR_OR_ID [--runs-root runs] [--video VIDEO_ID]
                    [--revision N] [--against previous|original|N] [--format text|json|markdown]
                    [--output PATH]
```

Prints every saved human revision with its timestamp and change summary. Diffs align captions by
field name and events by `event_id` (not list position); an event addition, removal, boundary,
evidence-frame list or caption change is reported separately. `--revision N` compares the saved
revision with its predecessor by default; `--against original` (or `0`) compares with the original
`annotations.jsonl`, which is never modified. The JSON output is suitable for scripts. The same
history is available at `GET /api/runs/{run_id}/revisions` (`history` plus the legacy `revisions`
last-revision map) and `GET /api/runs/{run_id}/videos/{video_id}/revisions/{n}/diff` in the web UI,
which shows a revision timeline and original/current switching for each annotated video.

## Configuration keys

Configuration lives in one JSON file. API keys are never placed in it; each model names the
environment variable that holds its key.

| Key | Default | Meaning |
| --- | --- | --- |
| `pipeline.window_ms` | `24000` | Processing window length. |
| `pipeline.overlap_ms` | `2000` | Overlap between consecutive windows; must be smaller than `window_ms`. |
| `pipeline.evidence_frames` | `8` | Frames sampled per window (at least 2). |
| `pipeline.output_name` | `annotations.jsonl` | Plain `.jsonl` filename of the final records. |
| `vlm.*`, `llm.*` | see below | Per-model endpoint settings. |

| Model key | Default | Meaning |
| --- | --- | --- |
| `base_url`, `api_key_env`, `model` | required | OpenAI-compatible endpoint, env var name for its key, model id. |
| `timeout_sec` | `120` | Per-request timeout. |
| `max_retries` | `2` | Transport-level retries in the OpenAI client (on 408/409/429/5xx). |
| `max_parse_retries` | `2` | Format-error retries with the validation error fed back to the model. |
| `max_tokens` | unset | Output cap for requests of this model; omit for the provider default. |
| `request_interval_sec` | `0.0` | Minimum spacing in seconds between consecutive requests to this model. Set it for free tiers that rate-limit bursts (the default VLM preset uses `1.5`). |
| `extra_body` | `{}` | Extra JSON fields merged into each request. |
| `vlm.frame_height` | `460` | Height frames are scaled to before JPEG encoding. |

## Environment and requirements

- Python 3.10 or newer.
- `ffmpeg` and `ffprobe` on `PATH` (frame extraction and duration probing).
- Outbound access to the configured VLM and LLM endpoints.
- One API key environment variable per model, as named in the config.

## Development

```bash
uv sync --locked           # install runtime and dev dependencies
uv run ruff check .        # lint
uv run pytest              # tests (no network or model calls)
uv build                   # sdist and wheel
```

The package bundles JSON Schemas for final annotations, QA records and evaluation reports under
`videocap/schemas/`.

## Python API

The same operations are available without the CLI or web UI. Functions are exported from
the top-level `videocap` package:

```python
from videocap import Config, run_pipeline, run_status, generate_qa, run_eval

config = Config.load("configs/videocap.json")
handle = run_pipeline("videos.jsonl", config, output_root="runs", run_id="nightly")
print(handle.run_id, handle.finished, handle.failures_by_stage())
records = handle.annotations()            # list[dict], in manifest order
qa = generate_qa(records, output="qa.jsonl")  # QARunResult with summary
report = run_eval(records, ["references.jsonl"])  # dict, v0.1 or v0.2 report
```

| Function | Purpose |
| --- | --- |
| `run_pipeline(manifest, config, output_root="runs", run_id=None, resume=False, split=None)` | Same as `videocap run`; returns a `RunHandle`. |
| `run_status(run_dir)` | Read an existing run directory as a `RunHandle` (from `summary.json` or reconstructed from artifacts). |
| `generate_qa(annotations, output=..., config=None, ...)` | Same as `videocap qa`; `annotations` may be a JSONL path or a list of records. Returns a `QARunResult`. |
| `run_eval(candidates, references, split="unspecified", tokenizer="cjk_char")` | Same as `videocap eval`; `references` is a list of paths, `NAME=PATH` strings or `ReferenceSet`s. Returns the report dict. |

`RunHandle` exposes `run_dir`, `summary`, `finished`, `annotations()`, `failures()`,
`failures_by_stage()` and `annotations_path` / `failures_path`. Model keys are read from the
environment named by `config.vlm.api_key_env` and `config.llm.api_key_env`, exactly as in the
CLI.

### Manifest from explicit files

```bash
uv run python scripts/create_manifest.py clip1.mp4 clip2.mp4 --output videos.jsonl --split test
```

Writes one record per file with absolute video paths, `ffprobe` durations, sanitized
`video_id`s (deduplicated with `_2`, `_3` suffixes) and optional `metadata.split`. The web UI
uses the same builder behind "Build manifest".

## Provider presets

`videocap providers` lists the built-in OpenAI-compatible presets. `--config NAME --output FILE`
writes that preset as a ready-to-edit config file.

| Preset | VLM | LLM | Key env |
| --- | --- | --- | --- |
| `zhipu_deepseek` (default) | Zhipu `glm-4.6v-flash` | DeepSeek `deepseek-flash` | `ZHIPU_API_KEY`, `DEEPSEEK_API_KEY` |
| `siliconflow` | `Qwen/Qwen3-VL-32B-Instruct` | `deepseek-ai/DeepSeek-V4.1-Flash` | `SILICONFLOW_API_KEY` |
| `openai` | `gpt-6-luna` | `gpt-6-luna` | `OPENAI_API_KEY` |
| `openrouter` | `qwen/qwen3-vl-30b-a3b-instruct` | `openai/gpt-6-luna` | `OPENROUTER_API_KEY` |
| `alibaba` | `qwen3-vl-plus` | `qwen-plus` | `DASHSCOPE_API_KEY` |
| `volcengine` | `doubao-seed-2-2-turbo-261215` | same | `ARK_API_KEY` |
| `gemini` | `gemini-3.8-flash` | same | `GEMINI_API_KEY` |
| `groq` | `meta-llama/llama-4-scout-17b-16e-instruct` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| `mistral` | `mistral-small-latest` (Mistral Small 4) | `mistral-small-latest` | `MISTRAL_API_KEY` |
| `together` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY` |
| `vllm` (local) | `Qwen/Qwen3-VL-8B-Instruct` | same | `LOCAL_API_KEY` (optional) |
| `ollama` (local) | `qwen3-vl:8b` | same | `LOCAL_API_KEY` (optional) |

Presets are starting points: vendor model catalogues change often, so edit the JSON to the
model or gateway endpoint available to your account. Any OpenAI Chat Completions compatible
endpoint (including self-hosted gateways) works by writing a normal `vlm`/`llm` block with
`base_url`, `api_key_env` and `model`; for localhost endpoints set `api_key_env` to
`LOCAL_API_KEY`, and the adapter sends a placeholder key when the environment variable is unset.

### Checking a configuration (`videocap doctor`)

```bash
uv run videocap doctor --config configs/videocap.json
uv run videocap providers --check --config ollama
```

For each model it prints `OK`/`FAIL`, whether the API key env is set, endpoint reachability
(`GET {base_url}/models`; no tokens are spent), whether the configured model id is served, and
for local runtimes a suggested `ollama pull` / `vllm serve` command. Exit code is 1 when a check
fails. Literal API keys pasted into a config (`api_key_env` or `extra_body`) are rejected by
`Config.from_dict` with the offending dotted path. `api_key_env=LOCAL_API_KEY` is a placeholder:
if set on a remote `base_url`, the adapter refuses it instead of sending a dummy key.

### Local runtimes

```bash
# vLLM (needs a GPU with enough VRAM for an 8B vision model)
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000 --max-model-len 32768
uv run videocap providers --config vllm --output configs/vllm.json
uv run videocap run videos.jsonl --config configs/vllm.json --output-root runs

# Ollama
ollama pull qwen3-vl:8b
uv run videocap providers --config ollama --output configs/ollama.json
uv run videocap run videos.jsonl --config configs/ollama.json --output-root runs
```

Local models must support OpenAI-style `image_url` data URIs (all presets above do).
`--config` also applies to `videocap qa --config` and `videocap ui --config`; the web UI's
"Choose a provider preset" selector fills the config box from the same list.

## Architecture

- `videocap/phases.py`: composable `Phase` graph for annotation (`PhaseGraph.default()` keeps the
  existing five-stage artifacts and stage error names). `VideoCap.phase_graph` can be replaced for
  experiments without editing the orchestration loop.
- `videocap/run_store.py`: file-backed run/revision/export/QA-pointer store. `jobs.RunBrowser` and
  `jobs.RevisionConflict` remain compatible aliases.
- `videocap/router.py`: pure WSGI request dispatch; `videocap/ui.py` is now the HTTP/SSE adapter
  and `videocap/qa_jobs.py` contains QA background-job execution.
- `videocap/factuality.py`: sentence-claim review, checkpoints and loaders. `qa` accepts
  `--factuality-config`; `eval` accepts `--factuality` as an optional input.
