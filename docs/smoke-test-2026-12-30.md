# Real end-to-end smoke test — 2026-12-30

First recorded run of the full pipeline with real providers (the Roadmap TODO item). No API keys
are stored in this document; keys were supplied only through environment variables.

## Configuration

| Role | Provider / model | Endpoint | Retries |
| --- | --- | --- | --- |
| VLM | Zhipu `glm-4.6v-flash` (free tier) | `https://open.bigmodel.cn/api/paas/v4` | `max_retries: 6`, `max_parse_retries: 3` |
| LLM | DeepSeek `deepseek-flash` | `https://api.deepseek.com` | `max_retries: 4` |

Both use `thinking.type: disabled` via `extra_body`. The smoke used `configs/videocap.json` with a
smaller pipeline for speed: 7 s windows, 1 s overlap, 3 evidence frames.

## Input

- Source: first 14 seconds of `assets/big-buck-bunny-demo.mp4`, scaled to 640 px wide, H.264.
- Manifest: one video `bbb_smoke`, `duration_ms: 14000` (probed with `ffprobe`).

## Step 1 — annotation (`videocap run`)

- First attempt: VLM window captions for 3 windows succeeded, DeepSeek proposed one event
  (`event_0000`, 0–14000 ms). Boundary review hit Zhipu HTTP 429 code `1305`
  (`该模型当前访问量过大，请您稍后再试`) after the client retry budget was exhausted; the run
  failed at stage `boundary_review`, and `resume` was used after a pause.
- Second attempt (`resume`): succeeded in 87.8 s. The boundary was tightened to `8636–13999 ms`;
  global captions synthesized for all five dimensions.
- Sample output: `short` = "A large, plump gray rabbit emerges from a grassy burrow, looks
  surprised, then relaxes and raises its arms in a triumphant gesture."

Observation: the free Zhipu tier genuinely rate-limits bursts; with 3 windows the VLM calls are
bursty. Raising `max_retries` (done in the repo config to 6 for the VLM) helps. Follow-up:
`request_interval_sec` (default 1.5 s on the VLM preset) paces consecutive requests to avoid the
burst in the first place.

## Step 2 — QA generation + LLM review (`videocap qa --config ... --report ... --review-config ...`)

- Succeeded in 5.2 s.
- Output records: 5 global template questions, 2 event questions, 2 generated short-answer
  questions (one generated item was dropped with `weak_grounding`). Total 9 examples for this
  1-event video; the multiple-choice item was skipped because a single-event video has no
  alternative boundary.
- Quality report: `rejected_total: 1`, `rejected_by_reason: {"weak_grounding": 1}`.
- LLM review over 9 examples: 5 `supported`, 4 `unsupported`, 0 `uncertain`. The four
  `unsupported` verdicts are the global questions whose answers describe content the reviewer
  did not see in the single cited event caption (it reviews against cited event evidence only),
  which is the expected behaviour of the review prompt rather than a pipeline failure.

## Step 3 — reproducibility notes

- Artifacts were written under a temporary directory outside the repository
  (`/tmp/videocap-real-smoke`): `runs/real-smoke/` (stages, annotations, failures, summary,
  progress) and `qa.jsonl`, `qa-report.json`, `qa_runs/real-qa/`.
- The repository default config now carries the retry values used above; no keys are written to
  `configs/videocap.json` or in run artifacts (`api_key_env` names only).
