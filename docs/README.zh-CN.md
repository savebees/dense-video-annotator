<h1 align="center">dense-video-annotator</h1>

<p align="center">
  <a href="../README.md"><ins>English</ins></a> | 简体中文
</p>

<p align="center">
  <img src="https://img.shields.io/badge/dense--video--annotator-2563eb?style=flat-square" alt="dense-video-annotator">
  <img src="https://img.shields.io/badge/video--eval-2563eb?style=flat-square" alt="video-eval">
  <img src="https://img.shields.io/badge/video--qa-2563eb?style=flat-square" alt="video-qa">
</p>

[**dense-video-annotator**](https://github.com/savebees/dense-video-annotator) 包含三个部分：用于生成密集视频标注的 `videocap`（包括概述、主体、背景、镜头和细节五类描述，以及带时间边界的语义事件）、用于生成有依据问答的 `video-qa`，以及用于评估标注质量的 `video-eval`。


## 📣 示例

<p align="center">
  <a href="../assets/big-buck-bunny-demo.mp4">
    <img src="../assets/big-buck-bunny-demo.gif" width="480" alt="大兔子从洞穴中醒来并探索阳光明媚的草地">
  </a>
  <br>
  <sub>Copyright © 2008 Blender Foundation · <a href="https://peach.blender.org/about/">CC BY 3.0</a></sub>
</p>

### VideoCap 输出

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "captions": {
    "short": "大兔子在昏暗的洞穴中醒来，走进明亮的草地，感受清晨、嗅闻一簇白花，并注意到一只紫色蝴蝶。",
    "main_object": "这只灰色的大兔子缓缓从洞穴中抬起头，爬到阳光下坐直身体，伸展手臂和后背，面带轻松的微笑环顾草地，俯身嗅闻白色花朵，随后转向一只紫色蝴蝶。",
    "background": "场景从大树下被草覆盖的昏暗洞穴转向阳光照耀的草地，周围分布着岩石、茂密的树木、起伏的绿色山丘、白色雏菊、紫色花朵和清澈的蓝天，小鸟与昆虫让宁静的环境更具生气。",
    "camera": "视频以洞穴的固定远景开场，在兔子醒来时切至特写，随后用中景和低角度镜头记录它走出洞穴并伸展身体，再交替使用面部与花朵特写、越肩草地镜头和高角度镜头，跟随它将注意力转向蝴蝶。",
    "detailed": "固定远景呈现大树下安静而昏暗的洞穴。兔子起初几乎隐藏在黑暗中，随后将头探入光线，睁开眼睛并望向洞口。它爬出洞穴，在入口旁的草地坐下，在温暖的阳光中缓慢伸展手臂、肩膀和后背。完全站起后，它仰头呼吸，带着平静的微笑环顾开阔草地，镜头在低角度和面部特写之间切换。它转向一片白花，俯身嗅闻花朵，画面从越肩视角切至花瓣间的面部特写。一只紫色蝴蝶在花旁飞舞，兔子注意到它，将视线移向草地，并跟随蝴蝶移动，视频以高角度镜头结束。"
  },
  "events": [
    {"event_id": "event_0000", "start_ms": 0, "end_ms": 7000, "evidence_frames_ms": [1000, 6000], "caption": "固定远景呈现大树下安静而昏暗的洞穴。兔子起初几乎隐藏在黑暗中，随后将头探入光线，睁开眼睛并望向洞口。"},
    {"event_id": "event_0001", "start_ms": 7000, "end_ms": 16000, "evidence_frames_ms": [8000, 15000], "caption": "兔子爬出洞穴，在入口旁的草地坐下，在温暖的阳光中缓慢伸展手臂、肩膀和后背。"},
    {"event_id": "event_0002", "start_ms": 16000, "end_ms": 25000, "evidence_frames_ms": [17000, 24000], "caption": "完全站起后，兔子仰头呼吸，带着平静的微笑环顾开阔草地，镜头在低角度和面部特写之间切换。"},
    {"event_id": "event_0003", "start_ms": 25000, "end_ms": 33000, "evidence_frames_ms": [26000, 32000], "caption": "兔子转向一片白花，俯身嗅闻花朵，画面从越肩视角切至花瓣间的面部特写。"},
    {"event_id": "event_0004", "start_ms": 33000, "end_ms": 40000, "evidence_frames_ms": [34000, 39000], "caption": "一只紫色蝴蝶在花旁飞舞。兔子注意到它，将视线移向草地，并跟随蝴蝶移动，视频以高角度镜头结束。"}
  ]
}
```

### video-qa

生成的 QA 示例：

```json
[
  {
    "qa_id": "bbb-0038-0078__global_main_object",
    "task": "action_recognition",
    "question": "视频中的主体依次执行了哪些动作？",
    "answer": "这只灰色的大兔子缓缓从洞穴中抬起头，爬到阳光下坐直身体，伸展手臂和后背，面带轻松的微笑环顾草地，俯身嗅闻白色花朵，随后转向一只紫色蝴蝶。",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_background",
    "task": "scene_transition",
    "question": "视频中的场景和背景如何变化？",
    "answer": "场景从大树下被草覆盖的昏暗洞穴转向阳光照耀的草地，周围分布着岩石、茂密的树木、起伏的绿色山丘、白色雏菊、紫色花朵和清澈的蓝天，小鸟与昆虫让宁静的环境更具生气。",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_detailed",
    "task": "temporal_reasoning",
    "question": "视频中的事件从开始到结束如何发展？",
    "answer": "固定远景呈现大树下安静而昏暗的洞穴。兔子起初几乎隐藏在黑暗中，随后将头探入光线，睁开眼睛并望向洞口。它爬出洞穴，在入口旁的草地坐下，在温暖的阳光中缓慢伸展手臂、肩膀和后背。完全站起后，它仰头呼吸，带着平静的微笑环顾开阔草地，镜头在低角度和面部特写之间切换。它转向一片白花，俯身嗅闻花朵，画面从越肩视角切至花瓣间的面部特写。一只紫色蝴蝶在花旁飞舞，兔子注意到它，将视线移向草地，并跟随蝴蝶移动，视频以高角度镜头结束。",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__event_0003__grounding",
    "task": "temporal_grounding",
    "question": "兔子俯身嗅闻一片白花这一事件发生在什么时间？",
    "answer": "25000 毫秒到 33000 毫秒。",
    "provenance": {"event_ids": ["event_0003"], "evidence_frames_ms": [26000, 32000]}
  }
]
```

### video-eval

video-eval 使用五维 caption F1、事件边界 IoU、事件 caption F1、时间覆盖率、全局与事件一致性，以及基于参考标注的幻觉率评估标注质量。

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

## 🚀 快速开始

VideoCap 需要 Python 3.10+、`ffmpeg`（且 `ffprobe` 在 `PATH` 中），以及 OpenAI-compatible VLM 和 LLM 接口。克隆仓库后，使用 `uv` 安装：

```bash
git clone https://github.com/savebees/dense-video-annotator.git
cd dense-video-annotator
uv sync --locked
```

也可以使用标准虚拟环境和 `pip`：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

在 [`configs/videocap.json`](../configs/videocap.json) 中设置 provider 和模型，导出 `api_key_env` 指定的 API key，然后运行：

```bash
export SILICONFLOW_API_KEY="..."
uv run videocap run videos.jsonl \
  --config configs/videocap.json \
  --output-root runs
```

使用 `pip` 时，请在已激活的虚拟环境中将 `uv run videocap` 替换为 `videocap`。

如果一批视频中途中断或部分视频失败，可以使用相同的 run ID 加上 `--resume` 续跑：

```bash
uv run videocap run videos.jsonl \
  --config configs/videocap.json \
  --output-root runs \
  --run-id my-run --resume
```

`videocap run` 会先用 `ffprobe` 检查所有视频：当 manifest 中的 `duration_ms` 与视频流实际时长相
差超过 500 ms 时，在发起任何模型调用前直接失败，避免花掉 API 预算才发现 manifest 过期或手改
错误。

如果 manifest 记录带有 `metadata.split`（例如来自 `--split-by-dir`），标注记录会带上同一个
`split`；给未带 split 的 manifest 加 `--split NAME` 可手动指定。`qa` 和 `eval` 未显式传
`--split` 时会读取输入记录唯一的 split（没有或混合时为 `unspecified`）；`qa` 遇到混用
split 的输入会要求显式传 `--split`。视频抽帧只缓存当前处理的视频，结束后立即释放，避免长
批次累积内存。

`--resume` 会校验 manifest 和 config 是否与上次一致，跳过已写入 `annotations.jsonl` 的视频，
只重跑其余视频；每处理完一个视频就会刷新结果。被边界审查拒绝的事件会记入
`stages/<video_id>/rejected_events.jsonl`，不会导致整条视频失败。

`failures.jsonl` 中每条失败记录都带有出错的 `stage`（`window_caption`、`event_proposal`、
`boundary_review`、`event_caption`、`global_caption` 或 `unknown`）、错误类型与消息。每轮运行
结束时会按阶段和错误类型统计失败数并打印到 stderr，同时写入 `summary.json` 的 `failures`
（API 中为 `summary["failures"]`），便于判断要先修配置/prompt 还是直接 `--resume`。

`max_parse_retries`（默认 `2`，按模型配置）控制格式校验失败时，将错误信息回传给模型并重试的
次数。回复在输出上限处被截断（`finish_reason=length`）时会报出实际 `max_tokens` 且不再盲目
重试；空回复会带上 `finish_reason`，便于排查推理模型预算不足。

`max_tokens`（可选，按模型配置）为该模型的每次 VLM/LLM 请求设置输出上限，覆盖窗口
caption、边界审查、事件 caption、事件提案、全局 caption 和 QA 生成；未设置或为 `null`
时请求不发送 `max_tokens`，由服务端使用自身默认值。推理类模型会消耗部分 token，可适当
调高，也可调低以控制成本；单次调用若显式传入 `max_tokens`，仍以该值为准。

使用 Claude Code、Codex 或其他 coding agent 时，可直接粘贴：

> 请在此仓库中使用我的 OpenAI-compatible VLM 和 LLM provider 与模型配置 VideoCap，将所有 API key 保存在环境变量中，根据我的视频目录生成 `videos.jsonl`，并完成单视频 smoke test。

## 📦 数据集准备

可以直接从视频目录生成 manifest；辅助脚本会递归扫描视频，并通过 `ffprobe` 读取每个视频的时长：

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output videos.jsonl
```

生成的 UTF-8 JSONL 每行对应一个视频：

```json
{"video_id":"video_001","video_path":"videos/video_001.mp4","duration_ms":68320}
{"video_id":"video_002","video_path":"videos/video_002.mp4","duration_ms":124500}
```

相对路径以 manifest 所在目录为基准解析。每个 `video_id` 必须唯一，视频文件必须存在，`duration_ms` 的单位为毫秒。

如需可复现的 train/dev/test 划分，将视频放在 `train/`、`dev/`、`test/` 等一级子目录中，并使用
`--split-by-dir` 加输出目录：

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output manifests --split-by-dir
```

脚本会为每个 split 写一个 manifest（`manifests/train.jsonl`、`manifests/test.jsonl` 等），每条
视频记录 `"metadata": {"split": "<目录名>"}`。直接放在根目录或放在名称不合法的 split 目录
下的视频会被拒绝。

## 🧪 质量评估与 QA

将候选标注与人工参考标注进行比较：

```bash
uv run videocap eval annotations.jsonl references.jsonl \
  --output report.json --split test
```

需要同时对比多份参考标注（例如两位标注员或两套参考标准）时，用 `NAME=PATH` 依次传入：

```bash
uv run videocap eval annotations.jsonl \
  expert_a=references_a.jsonl expert_b=references_b.jsonl \
  --output comparison.json --split test
```

多参考报告（`videocap-eval/v0.2`）会保存每份参考的宏平均指标和逐视频分数，并给出每项指标
的高低方向与胜出参考（并列时 `winner` 为 `null`）。所有参考必须与候选标注覆盖相同的
`video_id` 集合。

给评估命令再加 `--format csv` 或 `--format markdown`，即可输出表格替代 JSON，适合贴进报告。
单参考和多参考都支持：CSV 用 `kind` 列（`video`、`aggregate` 或 `reference`）区分行类型，
Markdown 在多参考时会列出每项指标的最佳参考。宏平均指标与 Markdown 对比表还会列出五维
caption F1（`caption_f1_short` 到 `caption_f1_detailed`）。JSON 仍是保留完整信息的格式。

`--tokenizer cjk_bigram` 会把默认的 CJK 按字分词改为重叠字符二元组（单字仍是单字，拉丁词不
变），让词序影响词面指标；报告会记录所用 tokenizer，默认仍为 `cjk_char` 以保持历史分数可比。

从标注生成有依据的 QA：

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --split train
```

`videocap qa` 默认会在模板题之外加入确定性的时间定位选择题（干扰项取自其他事件边界）；
传入 `--no-choices` 可关闭。要再加入由 LLM 生成、带事件 ID 和证据帧的短问答题，请提供 LLM
配置：

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --config configs/videocap.json --generated-questions 4
```

生成的单个题目如果与时间定位模板题重复、与已有题目重复，或答案与其引用事件 caption 的
token F1 低于 `QA_ANSWER_F1_MIN`（0.5），只剔除该题，不会让整批失败；随后会补发一次请求，按
差额要求模型补题，最多 `max_parse_retries` 轮。若整条回复没有可用题目或不是合法 JSON，才会
带着错误反馈让模型重试。有剔除时会记在 QA 记录的 `rejected` 字段。这仍是词汇层面的检查。
加 `--report qa-report.json` 可输出每条题目的 `answer_grounding_f1` 分数与 `duplicate_questions`。

`qa` 会把每个视频的进度保存在 `--output-root`（默认 `qa_runs`）下的 run 目录中；用 `--run-id`
与 `--resume` 可在校验输入与设置未变后，跳过已完成视频只重跑失败的视频：

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --output-root qa_runs --run-id train-qa
uv run videocap qa annotations.jsonl --output qa.jsonl --output-root qa_runs --run-id train-qa --resume
```

`--max-batch-failures N` 在连续失败 N 个视频后停止并保留已完成结果；失败项写入 run 目录的
`failures.jsonl` 并在结束时打印汇总。运行中按 Ctrl-C 会优雅停止，并在 `summary.json` 写入
`"interrupted": true`（同时提示用 `--resume` 继续），已完成视频全部保留。

加 `--review-config`（另一个模型配置）和 `--report` 后，LLM 会复核答案是否得到其引用事件
caption 的支持。同一个视频的全部待复核题目会合并成一次请求；判定
（`supported`/`unsupported`/`uncertain`）与理由只写在报告每条视频的 `reviews` 下，不改动 QA
记录；报告顶层的 `review_summary` 给出按视频和按复核模型的计数。复核结果按 `qa_id` 落盘，
`--resume` 时复用。质量报告还会列出 `rejected_total` 与 `rejected_by_reason`，便于发现高丢弃率。

写入前，每条 QA 都会依据源事件校验 provenance：事件 ID 必须存在，证据帧必须落在引用事件内。

## TODO

- [x] 完成 video-eval，支持可配置的参考标注评估指标和可复现的数据集级质量报告。
- [x] Grounded QA 生成，支持时间定位选择题、单题过滤与断点续跑。
- [x] 可选 LLM 答案复核（`supported` / `unsupported` / `uncertain`），结果写入 QA 报告。
- [ ] 记录一次真实的 VLM QA smoke test（当前复核路径仅在测试中用 stub 覆盖）。

## 🩷 致谢

感谢以下开源项目对 VideoCap 设计的启发。

- [AuroraCap](https://github.com/wenhaochai/aurora)：VDC 五维视频 caption 分类与 prompt 设计。
- [MVBench](https://github.com/OpenGVLab/Ask-Anything)：面向能力的视频时序理解任务分类。
- [TempCompass](https://github.com/llyx97/TempCompass)：时序感知维度与 QA 任务设计。

## License

VideoCap 使用 [MIT License](../LICENSE) 发布。
