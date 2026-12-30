<h1 align="center">dense-video-annotator</h1>

<p align="center">
  English | <a href="docs/README.zh-CN.md"><ins>简体中文</ins></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/dense--video--annotator-2563eb?style=flat-square" alt="dense-video-annotator">
  <img src="https://img.shields.io/badge/video--eval-2563eb?style=flat-square" alt="video-eval">
  <img src="https://img.shields.io/badge/video--qa-2563eb?style=flat-square" alt="video-qa">
</p>

Dense video annotation with temporally grounded events, grounded QA generation, and
reference-based quality evaluation.

- **`videocap`** — five-dimension captions (summary, subject, background, camera, details) and timestamped semantic events.
- **`video-qa`** — grounded QA generation with event and evidence-frame provenance.
- **`video-eval`** — deterministic quality evaluation against reviewed references.

## ✨ What you get

Given a local video, `videocap` produces one annotation record: five captions plus semantic events
whose boundaries were checked against sampled frames.

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "captions": {"short": "Big Buck Bunny wakes inside a shaded burrow, steps into a bright meadow, ...", "...": "..."},
  "events": [
    {"event_id": "event_0000", "start_ms": 0, "end_ms": 7000, "evidence_frames_ms": [1000, 6000], "caption": "A quiet wide shot holds on the dark burrow ..."}
  ]
}
```

From there, `videocap qa` derives template questions, temporal-grounding multiple-choice items and
optional LLM-written short answers; `videocap eval` scores annotations against reference records.

[See the full demo and output examples →](docs/examples.md) (includes the demo video and complete
JSON for all three components).

## 🖥️ Interface

```bash
uv run videocap ui        # http://127.0.0.1:8765
```

A local web workbench lists runs, starts new annotation jobs, shows live progress and
failures, and lets you play each video beside its event timeline, captions and QA records.
By default it accepts loopback requests only; pass `--token` (or `VIDEOCAP_UI_TOKEN`) to serve
on other interfaces and `--allowed-host` for extra hostnames.
Jobs are ordinary run directories, so the CLI can resume or export them at any time. The QA tab
can also start LLM question generation and LLM answer review jobs and shows the review report.
Jobs can be cancelled and resumed, and captions or event boundaries can be revised in place
(with the original annotation kept). See [docs/ui.md](docs/ui.md) for the API and details.

## 🧭 How it works

| Stage | Runs on | Output |
| --- | --- | --- |
| Window caption | VLM | Five captions per 24 s window (2 s overlap) |
| Event proposal | LLM | Ordered event blocks with short captions |
| Boundary review | VLM | Coarse-to-fine start/end timestamps chosen from sampled frames |
| Event caption | VLM | One grounded caption per accepted event |
| Global caption | LLM | Five video-level captions |
| QA (optional) | LLM | Grounded questions with event IDs and evidence frames |
| Eval (optional) | — | Deterministic F1/IoU/coverage metrics per video |

Any stage can be inspected on disk under `runs/<run-id>/stages/<video_id>/`. The pipeline is
detailed in [docs/pipeline.md](docs/pipeline.md).

## 🚀 Quick start

Requirements: Python 3.10+, `ffmpeg` with `ffprobe` on `PATH`, and an OpenAI-compatible VLM and
LLM endpoint.

```bash
git clone https://github.com/savebees/dense-video-annotator.git
cd dense-video-annotator
uv sync --locked
```

Prefer `pip`? `python -m venv .venv && source .venv/bin/activate && pip install -e .`, then use
`videocap` instead of `uv run videocap` below.

1. Pick a provider configuration. The example config uses the cheapest default pair — Zhipu
   `glm-4.6v-flash` for the VLM and DeepSeek `deepseek-flash` for the LLM. Other providers and
   local runtimes ship as presets:

   ```bash
   uv run videocap providers                       # list all presets
   uv run videocap providers --config siliconflow --output configs/siliconflow.json
   ```

   Then edit the resulting JSON (or [`configs/videocap.json`](configs/videocap.json)) to point at
   the models you want. Run `uv run videocap doctor --config configs/videocap.json` to check the
   key env vars, endpoint reachability and model ids before spending tokens.
2. Export the API key named by `api_key_env`:

   ```bash
   export ZHIPU_API_KEY="..."      # VLM key
   export DEEPSEEK_API_KEY="..."   # LLM key
   ```

   Each preset names its own environment variables. Local OpenAI-compatible runtimes (Ollama,
   vLLM) use `LOCAL_API_KEY`; when it is unset they send a placeholder key, and no real key is
   required. See [docs/reference.md](docs/reference.md#provider-presets) for the full provider
   matrix.

3. Run a batch:

   ```bash
   uv run videocap run videos.jsonl \
     --config configs/videocap.json \
     --output-root runs
   ```

The run directory is printed on success; results land in `annotations.jsonl` there.

## 📦 Prepare data

Create a manifest from a directory of videos:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output videos.jsonl
```

Each line is one video; relative paths resolve from the manifest's directory.

```json
{"video_id":"video_001","video_path":"videos/video_001.mp4","duration_ms":68320}
{"video_id":"video_002","video_path":"videos/video_002.mp4","duration_ms":124500}
```

For reproducible splits, keep videos under `train/`, `dev/`, `test/` and write one manifest per
split:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output manifests --split-by-dir
```

This writes `manifests/train.jsonl`, `manifests/test.jsonl`, ... and tags each record with
`metadata.split`. See [docs/reference.md](docs/reference.md) for rules and edge cases.

## 🛟 Long batches and failures

- **Preflight** — every video is probed with `ffprobe` before any model call; a manifest duration
  off by more than 500 ms stops the run.
- **Resume** — rerun with the same `--run-id` to skip saved videos and retry the rest:

  ```bash
  uv run videocap run videos.jsonl --config configs/videocap.json \
    --output-root runs --run-id my-run --resume
  ```

- **Failures** — `failures.jsonl` records the failing stage, error type and message; totals by
  stage and error type are printed at the end of a run and saved in `summary.json`.
- **Rejected events** — events a boundary review finds inconsistent are logged under
  `stages/<video_id>/rejected_events.jsonl`; the rest of the video still succeeds.

## ⚙️ Model settings

Each model (`vlm`, `llm`) accepts these optional settings:

| Setting | Purpose |
| --- | --- |
| `max_tokens` | Output cap for every request from this model. Omit or use `null` to let the provider decide. Raise it for reasoning models. |
| `max_parse_retries` | How many times (default 2) a response that fails format validation is sent back with the error. |
| `timeout_sec`, `max_retries` | Per-request timeout and transport retry count. |
| `extra_body` | Extra JSON fields merged into each request for non-standard providers. |

A reply cut off by the output limit is reported with the effective `max_tokens` and is not
retried; an empty reply reports its `finish_reason`.

## 🧪 Evaluate and generate QA

Score annotations against reviewed references, or compare against several named references at once:

```bash
uv run videocap eval annotations.jsonl references.jsonl \
  --output report.json --split test

uv run videocap eval annotations.jsonl expert_a=a.jsonl expert_b=b.jsonl \
  --output comparison.json --split test
```

Add `--format csv` or `--format markdown` for a table instead of JSON. `--tokenizer cjk_bigram`
switches CJK metrics from per-character to overlapping character bigrams; the default remains
`cjk_char` for comparable scores.

Generate QA from annotations:

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --split train

# add LLM-written short answers
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --config configs/videocap.json --generated-questions 4

# review every answer with an LLM and write a quality report
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --report qa-report.json --review-config configs/videocap.json
```

`qa` checkpoints progress under `qa_runs/<run-id>/` and resumes with `--run-id ... --resume`.
Full flags, report fields and resume rules live in [docs/qa.md](docs/qa.md) and
[docs/eval.md](docs/eval.md).

## 🤖 Give this to a coding agent

Paste into Claude Code, Codex or another agent:

> Configure VideoCap in this repository using my OpenAI-compatible VLM and LLM providers and models,
> keep all API keys in environment variables, generate `videos.jsonl` from my video directory, and
> run a one-video smoke test.

## 📚 Documentation

- [Local web interface](docs/ui.md) · [Pipeline and outputs](docs/pipeline.md)
- [Dataset preparation, CLI and config reference](docs/reference.md)
- [Evaluation metrics and formats](docs/eval.md) · [QA generation and review](docs/qa.md)
- [Full examples](docs/examples.md) · [中文文档](docs/README.zh-CN.md)

## 🗺️ Roadmap

- [x] Reference-based evaluation with reproducible dataset-level reports.
- [x] Grounded QA: template, multiple-choice, LLM-generated, filtered and resumable.
- [x] Optional LLM answer review in the QA report.
- [x] Recorded real VLM/LLM end-to-end smoke test — see [docs/smoke-test-2026-12-30.md](docs/smoke-test-2026-12-30.md).
- [x] Per-model `request_interval_sec` pacing for free-tier rate limits (default VLM: 1.5 s).

## 🩷 Acknowledgements

- [AuroraCap](https://github.com/wenhaochai/aurora) — VDC five-dimension caption taxonomy.
- [MVBench](https://github.com/OpenGVLab/Ask-Anything) — capability-oriented temporal task taxonomy.
- [TempCompass](https://github.com/llyx97/TempCompass) — temporal-perception dimensions and QA design.

## License

Released under the [MIT License](LICENSE).

## 📈 Dataset summaries and revision history

- `videocap qa-report RUN_OR_REPORT ... --output summary.json` aggregates QA quality and LLM review verdicts across runs.
- `videocap eval-report REPORT_OR_DIR ... --output summary.json` aggregates evaluation reports across runs.
- `videocap revisions --run RUN --video VIDEO` shows saved human revision history and structured field/event diffs; the web UI adds a revision timeline and original/current view.
