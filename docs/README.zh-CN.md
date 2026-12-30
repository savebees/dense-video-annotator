<h1 align="center">dense-video-annotator</h1>

<p align="center">
  <a href="../README.md"><ins>English</ins></a> | 简体中文
</p>

<p align="center">
  <img src="https://img.shields.io/badge/dense--video--annotator-2563eb?style=flat-square" alt="dense-video-annotator">
  <img src="https://img.shields.io/badge/video--eval-2563eb?style=flat-square" alt="video-eval">
  <img src="https://img.shields.io/badge/video--qa-2563eb?style=flat-square" alt="video-qa">
</p>

密集视频标注：时间定位的语义事件、有依据的 QA 生成，以及基于参考标注的质量评估。

- **`videocap`** —— 五维描述（概述、主体、背景、镜头、细节）与带时间边界的语义事件。
- **`video-qa`** —— 带事件与证据帧来源的 grounded QA 生成。
- **`video-eval`** —— 基于人工参考的确定性质量评估。

## ✨ 能得到什么

给一段本地视频，`videocap` 产出一条标注记录：五段描述，加上边界经过抽帧核对的语义事件。

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "captions": {"short": "大兔子在昏暗的洞穴中醒来，走进明亮的草地……", "...": "..."},
  "events": [
    {"event_id": "event_0000", "start_ms": 0, "end_ms": 7000, "evidence_frames_ms": [1000, 6000], "caption": "固定远景呈现大树下安静而昏暗的洞穴……"}
  ]
}
```

在此基础上，`videocap qa` 可派生模板题、时间定位选择题和可选的 LLM 短问答；`videocap eval`
用参考标注给结果打分。

[查看完整示例与输出 →](examples.md)（含演示视频和三个组件的完整 JSON）。

## 🖥️ 界面

```bash
uv run videocap ui        # http://127.0.0.1:8765
```

本地 Web 工作台默认只接受本机回环请求；需要对外共用时用 `--token`（或环境变量
`VIDEOCAP_UI_TOKEN`）设置访问令牌，并用 `--allowed-host` 声明额外主机名。
本地 Web 工作台可查看运行列表、启动新的标注任务、实时查看进度与失败，并在播放器旁展示
事件时间轴、字幕和 QA 记录；页面通过 SSE 自动刷新运行状态。QA 标签还可发起 LLM 题目生成
和答案复核任务并展示复核报告；任务支持取消与续跑，字幕和事件边界可在界面修订（原始标注
保持不变）。任务就是普通的 run 目录，CLI 随时可以续跑或导出。细节见 [ui.md](ui.md)（英文）。

## 🧭 工作流程

| 阶段 | 调用 | 产出 |
| --- | --- | --- |
| 窗口 caption | VLM | 每 24 秒窗口的五维描述（重叠 2 秒） |
| 事件提案 | LLM | 按顺序排列的事件块与短标题 |
| 边界审查 | VLM | 从粗到细，在给定帧中选择起止时间 |
| 事件 caption | VLM | 每个通过事件的一段事实描述 |
| 全局 caption | LLM | 整条视频的五维描述 |
| QA（可选） | LLM | 带事件 ID 与证据帧的问答 |
| 评估（可选） | — | 逐视频的确定性 F1 / IoU / 覆盖率指标 |

每个阶段的中间产物都保存在 `runs/<run-id>/stages/<video_id>/` 下，细节见
[pipeline.md](pipeline.md)（英文）。

## 🚀 快速开始

环境要求：Python 3.10+、带 `ffprobe` 的 `ffmpeg`，以及 OpenAI-compatible 的 VLM 和 LLM 接口。

```bash
git clone https://github.com/savebees/dense-video-annotator.git
cd dense-video-annotator
uv sync --locked
```

也可以 `python -m venv .venv && source .venv/bin/activate && pip install -e .`，之后把下文
`uv run videocap` 换成 `videocap`。

1. 选择 provider 配置。示例配置使用最便宜的默认组合：智谱 `glm-4.6v-flash` 做 VLM、DeepSeek
   `deepseek-flash` 做 LLM。其他云厂商和本地运行时都提供预设：

   ```bash
   uv run videocap providers                       # 查看全部预设
   uv run videocap providers --config siliconflow --output configs/siliconflow.json
   ```

   也可以直接编辑 [`configs/videocap.json`](../configs/videocap.json)。
2. 导出 `api_key_env` 指定的环境变量：

   ```bash
   export ZHIPU_API_KEY="..."      # VLM 密钥
   export DEEPSEEK_API_KEY="..."   # LLM 密钥
   ```

   每个预设会提示自己需要的环境变量。本地 OpenAI 兼容运行时（Ollama、vLLM）默认使用
   `LOCAL_API_KEY`，未设置时会发送占位密钥，不需要真实 key。完整清单见
   [reference.md](reference.md#provider-presets)（英文）。

3. 运行：

   ```bash
   uv run videocap run videos.jsonl \
     --config configs/videocap.json \
     --output-root runs
   ```

成功后会打印 run 目录，标注结果在其中的 `annotations.jsonl`。

## 📦 准备数据

从视频目录生成 manifest：

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output videos.jsonl
```

每行一个视频，相对路径以 manifest 所在目录为基准：

```json
{"video_id":"video_001","video_path":"videos/video_001.mp4","duration_ms":68320}
{"video_id":"video_002","video_path":"videos/video_002.mp4","duration_ms":124500}
```

需要可复现的 train/dev/test 划分时，把视频放在 `train/`、`dev/`、`test/` 等目录下：

```bash
uv run python scripts/prepare_dataset.py /path/to/videos --output manifests --split-by-dir
```

脚本会为每个 split 写一个 manifest 并打上 `metadata.split` 标签；规则见
[reference.md](reference.md)（英文）。

## 🛟 长批次与失败处理

- **预检**：调用模型前先用 `ffprobe` 核对每个视频；manifest 时长偏差超过 500 ms 立即停止。
- **续跑**：用同一个 `--run-id` 加 `--resume`，跳过已保存的视频并重试其余部分：

  ```bash
  uv run videocap run videos.jsonl --config configs/videocap.json \
    --output-root runs --run-id my-run --resume
  ```

- **失败定位**：`failures.jsonl` 记录出错阶段、错误类型和消息；结束时按阶段和错误类型汇总，
  同时写入 `summary.json`。
- **被拒事件**：边界审查认为不一致的事件记在 `stages/<video_id>/rejected_events.jsonl`，
  不影响该视频其余事件。

## ⚙️ 模型设置

`vlm` 和 `llm` 均支持以下可选设置：

| 设置 | 作用 |
| --- | --- |
| `max_tokens` | 该模型每次请求的输出上限；省略或 `null` 时由服务端决定，推理模型可调高。 |
| `max_parse_retries` | 格式校验失败时把错误回传给模型重试的次数（默认 2）。 |
| `timeout_sec`、`max_retries` | 单次请求超时与传输层重试次数。 |
| `extra_body` | 合并进请求的额外 JSON 字段，用于非标准 provider。 |

回复因输出上限被截断时会报出实际 `max_tokens` 且不盲目重试；空回复会带上 `finish_reason`。

## 🧪 评估与 QA

给标注打分，可同时对比多份命名参考：

```bash
uv run videocap eval annotations.jsonl references.jsonl \
  --output report.json --split test

uv run videocap eval annotations.jsonl expert_a=a.jsonl expert_b=b.jsonl \
  --output comparison.json --split test
```

加 `--format csv` 或 `--format markdown` 输出表格；`--tokenizer cjk_bigram` 把 CJK 指标从
按字改为重叠字符二元组，默认 `cjk_char` 保持分数可比。

从标注生成 QA：

```bash
uv run videocap qa annotations.jsonl --output qa.jsonl --split train

# 加入 LLM 生成的短问答
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --config configs/videocap.json --generated-questions 4

# 用 LLM 复核答案并输出质量报告
uv run videocap qa annotations.jsonl --output qa.jsonl \
  --report qa-report.json --review-config configs/videocap.json
```

`qa` 会把进度保存在 `qa_runs/<run-id>/`，用 `--run-id ... --resume` 续跑。完整选项、报告字段
与续跑规则见 [eval.md](eval.md) 和 [qa.md](qa.md)（英文）。

## 🤖 交给 coding agent

可直接粘贴到 Claude Code、Codex 等工具中：

> 请在此仓库中使用我的 OpenAI-compatible VLM 和 LLM provider 与模型配置 VideoCap，将所有 API
> key 保存在环境变量中，根据我的视频目录生成 `videos.jsonl`，并完成单视频 smoke test。

## 📚 文档

- [本地 Web 界面](ui.md) · [流水线与产物](pipeline.md)
- [数据准备、CLI 与配置参考](reference.md)
- [评估指标与格式](eval.md) · [QA 生成与复核](qa.md)
- [完整示例](examples.md) · [English README](../README.md)

## 🗺️ Roadmap

- [x] 基于参考标注的评估与可复现的数据集级报告。
- [x] Grounded QA：模板题、选择题、LLM 生成、单题过滤与断点续跑。
- [x] QA 报告中的可选 LLM 答案复核。
- [x] 已记录一次真实 VLM/LLM 端到端 smoke test，见 [smoke-test-2026-12-30.md](smoke-test-2026-12-30.md)。
- [x] 模型级 `request_interval_sec` 请求间隔，避免免费额度限流（默认 VLM 为 1.5 秒）。

## 🩷 致谢

- [AuroraCap](https://github.com/wenhaochai/aurora) —— VDC 五维视频 caption 分类。
- [MVBench](https://github.com/OpenGVLab/Ask-Anything) —— 视频时序理解任务分类。
- [TempCompass](https://github.com/llyx97/TempCompass) —— 时序感知维度与 QA 设计。

## License

基于 [MIT License](../LICENSE) 发布。

## 📈 数据集汇总与修订历史

- `videocap qa-report RUN_OR_REPORT ... --output summary.json` 汇总多次运行的 QA 质量与 LLM 复核 verdict。
- `videocap eval-report REPORT_OR_DIR ... --output summary.json` 汇总多次运行的评估报告。
- `videocap revisions --run RUN --video VIDEO` 查看人工修订历史及按字段/事件对齐的差异；Web UI 提供修订时间线和原始/当前标注切换。
