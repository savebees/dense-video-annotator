<h1 align="center">dense-video-annotator</h1>

<p align="center">
  English | <a href="docs/README.zh-CN.md"><ins>简体中文</ins></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/dense--video--annotator-2563eb?style=flat-square" alt="dense-video-annotator">
  <img src="https://img.shields.io/badge/video--eval-2563eb?style=flat-square" alt="video-eval">
  <img src="https://img.shields.io/badge/video--qa-2563eb?style=flat-square" alt="video-qa">
</p>

[**dense-video-annotator**](https://github.com/savebees/dense-video-annotator) brings together three components: `videocap` for dense video annotation with five descriptions—summary, subject, background, camera, and details—plus timestamped semantic events; `video-qa` for grounded QA generation; and `video-eval` for annotation quality evaluation.


## 📣 Demo

<p align="center">
  <a href="assets/big-buck-bunny-demo.mp4">
    <img src="assets/big-buck-bunny-demo.gif" width="480" alt="Big Buck Bunny wakes in his burrow and explores a sunny meadow">
  </a>
  <br>
  <sub>Copyright © 2008 Blender Foundation · <a href="https://peach.blender.org/about/">CC BY 3.0</a></sub>
</p>

### VideoCap output

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "captions": {
    "short": "Big Buck Bunny wakes inside a shaded burrow, steps into a bright meadow, pauses to take in the morning, smells a cluster of white flowers, and notices a purple butterfly.",
    "main_object": "The large gray rabbit slowly raises his head from the burrow, crawls into the sunlight, sits upright, stretches his arms and back, scans the meadow with a relaxed smile, bends toward white blossoms, and turns to follow a purple butterfly.",
    "background": "The sequence moves from a dark, grass-lined burrow beneath a broad tree into a sunlit meadow bordered by rocks, leafy trees, rolling green hills, white daisies, purple flowers, and a clear blue sky; small birds and insects animate the otherwise calm landscape.",
    "camera": "It opens with a static wide view of the burrow, moves into a close-up as the rabbit wakes, cuts to medium and low-angle shots as he emerges and stretches, then alternates between close-ups of his face and the flowers, an over-the-shoulder meadow view, and a high-angle shot tracking his attention toward the butterfly.",
    "detailed": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance. The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight. Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views. He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals. A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view."
  },
  "events": [
    {"event_id": "event_0000", "start_ms": 0, "end_ms": 7000, "evidence_frames_ms": [1000, 6000], "caption": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance."},
    {"event_id": "event_0001", "start_ms": 7000, "end_ms": 16000, "evidence_frames_ms": [8000, 15000], "caption": "The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight."},
    {"event_id": "event_0002", "start_ms": 16000, "end_ms": 25000, "evidence_frames_ms": [17000, 24000], "caption": "Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views."},
    {"event_id": "event_0003", "start_ms": 25000, "end_ms": 33000, "evidence_frames_ms": [26000, 32000], "caption": "He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals."},
    {"event_id": "event_0004", "start_ms": 33000, "end_ms": 40000, "evidence_frames_ms": [34000, 39000], "caption": "A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view."}
  ]
}
```

### video-qa

Generated QA examples:

```json
[
  {
    "qa_id": "bbb-0038-0078__global_main_object",
    "task": "action_recognition",
    "question": "What actions does the main subject perform throughout the video?",
    "answer": "The large gray rabbit slowly raises his head from the burrow, crawls into the sunlight, sits upright, stretches his arms and back, scans the meadow with a relaxed smile, bends toward white blossoms, and turns to follow a purple butterfly.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_background",
    "task": "scene_transition",
    "question": "How does the setting or background change throughout the video?",
    "answer": "The sequence moves from a dark, grass-lined burrow beneath a broad tree into a sunlit meadow bordered by rocks, leafy trees, rolling green hills, white daisies, purple flowers, and a clear blue sky; small birds and insects animate the otherwise calm landscape.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_detailed",
    "task": "temporal_reasoning",
    "question": "How do the events unfold from beginning to end?",
    "answer": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance. The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight. Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views. He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals. A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__event_0003__grounding",
    "task": "temporal_grounding",
    "question": "When does this event occur: He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals.",
    "answer": "From 25000 ms to 33000 ms.",
    "provenance": {"event_ids": ["event_0003"], "evidence_frames_ms": [26000, 32000]}
  }
]
```

### video-eval

video-eval evaluates annotation quality against reviewed references using five-dimension caption F1, temporal event IoU, event-caption F1, temporal coverage, global-event consistency, and reference-supported hallucination.

```json
{
  "video_id": "bbb-0038-0078",
  "accepted": true,
  "caption_f1_by_dimension": {
    "short": 0.706,
    "main_object": 0.585,
    "background": 0.580,
    "camera": 0.527,
    "detailed": 0.943
  },
  "matched_events": 5,
  "candidate_events": 5,
  "reference_events": 5,
  "metrics": {
    "global_caption_f1": 0.668,
    "event_boundary_iou": 0.902,
    "event_caption_f1": 0.930,
    "temporal_coverage": 1.0,
    "temporal_coverage_delta": 0.100,
    "consistency": 1.0,
    "hallucination": 0.242
  }
}
```

## 🚀 Quick start

VideoCap requires Python 3.10+, `ffmpeg` (with `ffprobe` on `PATH`), and OpenAI-compatible VLM and LLM endpoints. Clone the repository, then install it with `uv`:

```bash
git clone https://github.com/savebees/dense-video-annotator.git
cd dense-video-annotator
uv sync --locked
```

Or use a standard virtual environment and `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Set the providers and models in [`configs/videocap.json`](configs/videocap.json), export the API key named by `api_key_env`, and run:

```bash
export SILICONFLOW_API_KEY="..."
uv run videocap run videos.jsonl \
  --config configs/videocap.json \
  --output-root runs
```

When using `pip`, replace `uv run videocap` with `videocap` inside the activated environment.

If a batch is interrupted or some videos fail, rerun with the same run ID and `--resume`:

```bash
uv run videocap run videos.jsonl \
  --config configs/videocap.json \
  --output-root runs \
  --run-id my-run --resume
```

`videocap run` first probes every video with `ffprobe` and stops before any model call when a
manifest `duration_ms` differs from the video stream duration by more than 500 ms. This catches
hand-edited or stale manifests before spending API budget.

If a manifest record carries `metadata.split` (for example from `--split-by-dir`), the
annotation record includes the same `split`; pass `--split NAME` to tag an untagged manifest.
When `qa` or `eval` is run without `--split`, they read the unique split carried by the input
records (`unspecified` if none or mixed); `qa` refuses mixed splits unless `--split` is given.
Video frames are extracted with `ffmpeg` and cached only for the video being processed, then
released, so long batches do not accumulate frames in memory.

`--resume` verifies that the manifest and config have not changed, skips videos already saved in
`annotations.jsonl`, and retries the rest. Results are rewritten after every video. Events rejected
by visual boundary review are recorded in `stages/<video_id>/rejected_events.jsonl` without
failing the rest of the video.

Each entry in `failures.jsonl` records the failing `stage` (`window_caption`, `event_proposal`,
`boundary_review`, `event_caption`, `global_caption`, or `unknown`), the error type, and the
message. After a run, the failure counts by stage and error type are printed to stderr and stored
under `failures` in `summary.json` (and `summary["failures"]` from the API). Use the breakdown to
decide whether to fix config or prompt issues or simply `--resume`.

`max_parse_retries` (default `2`, set per model) controls how many times a response that fails
format validation is sent back to the model together with the validation error. A response cut
off at the output limit (`finish_reason=length`) is reported with the effective `max_tokens`
instead of being retried, and an empty reply reports its `finish_reason`, so a too-small budget
for reasoning models is easy to diagnose.

`max_tokens` (optional, per model) sets the completion length for every VLM or LLM request:
window captions, boundary review, event captions, event proposals, global captions, and QA
generation. When omitted or `null`, the request does not send `max_tokens` and the provider uses
its own default. Set it higher for reasoning models that spend tokens on hidden reasoning, or
lower to cut cost. An explicit per-call `max_tokens` still overrides the configured value.

For Claude Code, Codex, or another coding agent, paste:

> Configure VideoCap in this repository using my OpenAI-compatible VLM and LLM providers and models, keep all API keys in environment variables, generate `videos.jsonl` from my video directory, and run a one-video smoke test.

## 📦 Dataset preparation

Generate a manifest directly from a video directory; the helper scans recursively and reads each duration with `ffprobe`:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output videos.jsonl
```

The generated UTF-8 JSONL contains one video per line:

```json
{"video_id":"video_001","video_path":"videos/video_001.mp4","duration_ms":68320}
{"video_id":"video_002","video_path":"videos/video_002.mp4","duration_ms":124500}
```

Relative paths are resolved from the manifest directory. Each `video_id` must be unique, each file must exist, and `duration_ms` is expressed in milliseconds.

To keep splits reproducible, put videos under first-level directories such as `train/`, `dev/` and
`test/` and pass `--split-by-dir` with an output directory:

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output manifests --split-by-dir
```

The script writes one manifest per split (`manifests/train.jsonl`, `manifests/test.jsonl`, ...) and
records `"metadata": {"split": "<directory name>"}` on every video. Videos directly in the root or
under a split directory whose name is not a plain name are rejected.

## 🧪 Quality evaluation and QA

Compare candidate annotations with reviewed references:

```bash
uv run videocap eval annotations.jsonl references.jsonl \
  --output report.json --split test
```

To compare candidate annotations against several reviewed reference sets (for example two
annotator experts or two reference standards), pass each reference as `NAME=PATH`:

```bash
uv run videocap eval annotations.jsonl \
  expert_a=references_a.jsonl expert_b=references_b.jsonl \
  --output comparison.json --split test
```

The multi-reference report (`videocap-eval/v0.2`) records macro metrics and per-video scores
for every reference, plus a per-metric comparison that states whether higher or lower is
better and names the winning reference (ties have `winner: null`). All references must cover
the same `video_id` set as the candidates.

For quick review or reports, pass `--format csv` or `--format markdown` to write a table instead
of JSON. Both single-reference and multi-reference runs are supported: CSV rows are tagged with
`kind` (`video`, `aggregate`, or `reference`), and the Markdown output lists the best reference
per metric for multi-reference runs. The macro aggregates and Markdown comparison also break out
the five caption dimensions (`caption_f1_short` through `caption_f1_detailed`). JSON remains the
lossless format with full provenance.

`--tokenizer cjk_bigram` replaces the default per-character CJK tokenization with overlapping
character bigrams (single-character runs stay unigrams; Latin words are unchanged), so word order
affects lexical metrics. Reports record which tokenizer produced them, and the default stays
`cjk_char` so earlier scores remain comparable.

Build grounded QA examples from annotations:

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --split train
```

`videocap qa` adds deterministic temporal-grounding multiple-choice examples (distractors come
from other event boundaries) alongside the template questions; pass `--no-choices` to omit them.
To add LLM-written short-answer questions grounded in event IDs and evidence frames, provide an
LLM config:

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --config configs/videocap.json --generated-questions 4
```

Generated items that duplicate the temporal template questions, repeat a previous question, or
have a token F1 against their cited event captions below `QA_ANSWER_F1_MIN` (0.5) are dropped
without discarding the rest of a usable batch; one refinement request asks for the missing count,
up to `max_parse_retries` rounds. A response with no usable items or broken JSON is sent back to
the LLM with corrective feedback. Dropped items are recorded under `rejected` on the QA record
when any were dropped. This catches answers that drift from cited evidence, but it is a lexical
check. Pass `--report qa-report.json` to write per-example `answer_grounding_f1` scores and
`duplicate_questions` for review.

`qa` saves progress per video in a run directory under `--output-root` (default `qa_runs`), with
`--run-id` and `--resume` for retrying failed or interrupted videos after checking the input and
settings unchanged:

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --output-root qa_runs --run-id train-qa
uv run videocap qa annotations.jsonl --output qa.jsonl --output-root qa_runs --run-id train-qa --resume
```

Use `--max-batch-failures N` to stop after N consecutive failed videos while keeping finished
results. Failures are written to `failures.jsonl` in the run directory and printed as a summary.
A Ctrl-C during a video stops the batch gracefully and writes `"interrupted": true` to
`summary.json` (plus an instruction to continue with `--resume`), keeping every completed video.

To review every exported answer against its cited event captions with an LLM, pass
`--review-config` with a separate model config and `--report`. All pending answers of one video
are sent in a single reviewer request; verdicts (`supported`, `unsupported`, `uncertain`) and
reasons are stored under `reviews` per video in the report only, and `review_summary` at the top
of the report gives verdict counts by video and by reviewer model. QA records are not modified.
Verdicts are checkpointed per `qa_id` and reused on `--resume`. The quality report also lists
`rejected_total` and `rejected_by_reason` so high drop rates are visible at a glance.

Every QA example is validated against the source events (known event IDs and in-range evidence frames) before it is written.

## TODO

- [x] Complete video-eval with configurable reference-based metrics and reproducible dataset-level quality reports.
- [x] Grounded QA generation with multiple-choice grounding, per-item filtering and resume.
- [x] Optional LLM answer review (`supported` / `unsupported` / `uncertain`) in the QA report.
- [ ] Recorded VLM QA smoke test (the review path is deterministic in tests only).

## 🩷 Acknowledgement

We are grateful to the following open-source projects that inspired the design of VideoCap.

- [AuroraCap](https://github.com/wenhaochai/aurora): The VDC five-dimensional video-caption taxonomy and prompt design.
- [MVBench](https://github.com/OpenGVLab/Ask-Anything): The capability-oriented taxonomy for temporal video understanding tasks.
- [TempCompass](https://github.com/llyx97/TempCompass): The temporal-perception dimensions and QA task design.

## License

VideoCap is released under the [MIT License](LICENSE).
