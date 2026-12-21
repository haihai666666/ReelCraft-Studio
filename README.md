<div align="center">

<img src="frontend/logo.png" alt="ReelCraft Studio" width="96" />

# ReelCraft Studio

基于 DeepAgents、LangGraph、Faster-Whisper 与 FFmpeg 的多智能体影视剪辑工作台

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#快速开始)
[![DeepAgents](https://img.shields.io/badge/DeepAgents-LangGraph-f59e0b)](#系统架构)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)](#api-接口)
[![Faster-Whisper](https://img.shields.io/badge/ASR-Faster--Whisper-38bdf8)](#工具链)
[![FFmpeg](https://img.shields.io/badge/Media-FFmpeg-a78bfa)](#工具链)

[项目主页](https://haihai666666.github.io/ReelCraft-Studio/) · [工作台界面](#工作台界面) · [成品示例](#剪辑成品示例) · [系统架构](#系统架构) · [工具链](#工具链) · [快速开始](#快速开始) · [API 接口](#api-接口)

</div>

---

## 简介

ReelCraft Studio 是一个面向本地电影素材库的智能剪辑工作台。输入自然语言需求（如定位某段台词名场面、制作多片段叠化混剪、截取表情包 GIF），系统会通过主控与两个专用子智能体协同完成定位、规划与剪辑输出：

- **索引优先定位**：有台词关键词时直接检索全片 Whisper SQLite 索引和上下文，模糊剧情才先看分场大纲。已验证且满足切点需求的时间锚点可直接复用，未入库、疑似漏词或切点存疑时再调用本地 `faster-whisper` 精校必要区间，结合静音边界确定入出点。
- **方案先落盘再执行**：多片段混剪任务先生成结构化 JSON 分镜方案（`/plans/*.json`），记录台词依据、片段边界、转场与时长。跨电影混剪通过 `save_mashup_plan` 校验保存，再交由剪辑子智能体执行。
- **工具结构化容错**：所有 FFmpeg/FFprobe 工具统一返回 JSON 状态（`ok` 与错误信息），超长裁剪、越界或转场冲突时由执行端根据报错信息自动调整参数重试。
- **Web 剪辑工作台**：后端使用 FastAPI + SSE 实时推送各角色思考、工具调用和新生成媒体，前端支持视频内嵌播放（HTTP Range 拖动）、成品画廊、分镜计划检视以及基于 SQLite 的多轮会话持久化。

---

## 工作台界面

### 主工作台（会话管理 · 本地电影库 · 成品画廊）

![ReelCraft Studio 工作台主界面](docs/assets/screenshots/workbench-main.png)

### 分镜计划检视（词级听音精校边界核查）

![分镜计划检视弹窗](docs/assets/screenshots/workbench-plan.png)

### 完整操作录屏（2 分钟端到端演示）

https://github.com/user-attachments/assets/febba0dd-a76e-400e-a6f4-5124fc0c139c

---

## 剪辑成品示例

### 1. 《夏洛特烦恼》王老师发火名场面混剪（MP4 · 16.5s）

https://github.com/user-attachments/assets/1932b30e-8e07-451b-a934-6837397ddad5

### 2. 《夏洛特烦恼》“马冬梅”经典梗表情包（GIF · 10.1s）

![马冬梅经典梗表情包](docs/assets/demos/ma_dongmei_meme_v2.gif)

---

## 系统架构

```mermaid
flowchart LR
    U[用户输入] --> UI[Web 工作台<br/>frontend/]
    UI <-->|HTTP / SSE| API[FastAPI 服务<br/>code/api_server.py]
    API --> COORD[主导演 Coordinator<br/>DeepAgents + SqliteSaver]

    COORD -->|task| RES[剧本考据员<br/>script-researcher]
    COORD -->|write_file| PLANS[剪辑计划<br/>agent_workspace/plans/]
    COORD -->|task| EDIT[剪辑执行师<br/>video-editor]

    RES --> T1[台词检索<br/>transcript_tools.py]
    RES --> T2[本地听音精校<br/>asr_tools.py]
    EDIT --> T3[FFmpeg 剪辑引擎<br/>video_tools.py]

    T1 --> DATA[(本地电影与台词<br/>data/movie_data & text_data)]
    T2 --> DATA
    T3 --> OUT[MP4 / GIF 输出<br/>data/output/]
    OUT -->|/media & /api/download| UI
```

### 角色分工与边界设计

| 角色                                 | 模块                                    | 职责说明                                                                               |
| :----------------------------------- | :-------------------------------------- | :------------------------------------------------------------------------------------- |
| **主导演 (`Coordinator`)**           | `code/movie_editor_agent/main_agent.py` | 意图分流（日常问答与上下文追问不调用工具）、任务拆解、`/plans/` 方案落盘与验收汇报     |
| **剧本考据员 (`script-researcher`)** | `code/movie_editor_agent/subagents.py`  | 索引优先检索、必要时大纲定位及局部听音精校、跨电影台词编排和计划校验 |
| **剪辑执行师 (`video-editor`)**      | `code/movie_editor_agent/subagents.py`  | 读取元信息，严格按精校时间表或计划文件执行裁剪、叠化拼接、GIF 导出，并处理异常重试     |

其他工程细节：

- **多轮记忆持久化**：使用 LangGraph `SqliteSaver`（WAL 模式）保存会话快照，重启服务后仍可按 `thread_id` 恢复上下文并复用已精校的时间锚点。每次新一轮执行重新读取当前 `agent_workspace/AGENTS.md`，历史对话和检查点保留。
- **路径隔离与熔断**：DeepAgent 内置文件工具限定在虚拟工作区（`code/agent_workspace/`），视频输出强制做文件名清洗防止路径穿越；SSE 流式层对连续无效沙箱路径调用做了熔断保护。

---

## 目录结构

```text
ReelCraft-Studio/
├── code/
│   ├── api_server.py                     # FastAPI + SSE 接口与静态资源挂载
│   ├── 0.ipynb / 1_deepagent.ipynb       # 历史调试与实验 Notebook
│   ├── agent_workspace/
│   │   ├── AGENTS.md                     # 智能体团队工作守则
│   │   └── plans/                        # 结构化 JSON 剪辑计划示例
│   └── movie_editor_agent/
│       ├── config.py                     # 路径管理、媒体库扫描与 LLM 初始化
│       ├── main_agent.py                 # 主智能体构建、SqliteSaver 与流式运行
│       ├── subagents.py                  # 双子智能体 Prompt 与工具绑定
│       └── tools/
│           ├── transcript_tools.py       # 媒体库发现、分场大纲、台词检索与上下文
│           ├── asr_tools.py              # Faster-Whisper 局部窗口听音精校
│           └── video_tools.py            # FFprobe 探测、裁剪、xfade 混剪、GIF 导出
├── frontend/                             # Web 剪辑工作台（HTML / CSS / JS）
├── docs/                                 # 项目静态展示页
├── data/                                 # 本地素材、输出与会话数据库（忽略提交）
│   ├── movie_data/
│   ├── text_data/
│   ├── output/
│   └── memory_data/
├── models/                               # 本地 Faster-Whisper 权重（忽略提交）
└── requirements.txt
```

---

## 工具链

| 模块                  | 工具                      | 绑定角色            | 说明与限制                                                                                           |
| :-------------------- | :------------------------ | :------------------ | :--------------------------------------------------------------------------------------------------- |
| `transcript_tools.py` | `list_movies`             | 全部                | 扫描本地媒体库，返回已匹配的视频与台词清单                                                           |
| `transcript_tools.py` | `get_movie_outline`       | `script-researcher` | 按每 10 分钟切片汇总高频说话人与代表台词，用于快速粗定位                                             |
| `transcript_tools.py` | `search_dialogue`         | `script-researcher` | 支持角色别名归一化与编码容错的台词关键词检索（带 mtime 缓存）                                        |
| `transcript_tools.py` | `get_dialogue_context`    | `script-researcher` | 查看目标时间点前后连续对话及相邻场次间隔                                                             |
| `asr_tools.py`        | `transcribe_audio_window` | `script-researcher` | 本地 `faster-whisper` 词级时间戳精校，按标点与 0.4s 停顿分句；单窗上限 120s，CUDA 优先并自动回退 CPU |
| `video_tools.py`      | `get_video_info`          | `video-editor`      | `ffprobe` 提取时长、分辨率、帧率与音视频编码                                                         |
| `video_tools.py`      | `cut_video_clip`          | `video-editor`      | 单段 MP4 精准裁剪，单段上限 45s                                                                      |
| `video_tools.py`      | `concat_video_clips`      | `video-editor`      | 多段素材拼接，支持 `xfade` 叠化转场与理论时长核算                                                    |
| `video_tools.py`      | `export_gif`              | `video-editor`      | `palettegen` + `paletteuse` 两遍调色板 GIF 导出，单文件上限 15s                                      |

---

## 快速开始

### 1. 环境依赖

- Python 3.11+
- FFmpeg 与 FFprobe（需配置到系统 `PATH`）
- 可选：NVIDIA GPU + CUDA 12（用于加速本地 `faster-whisper`，无 GPU 时自动使用 CPU `int8`）

### 2. 安装 Python 包

```bash
pip install -r requirements.txt
```

如需在 Windows + NVIDIA CUDA 12 环境下启用 GPU 听音加速，可额外安装：

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

### 3. 配置环境变量

在 `code/` 目录下新建 `.env` 文件：

```env
# OpenAI 兼容接口配置
SILICONFLOW_API_KEY=your_api_key_here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
MODEL_NAME=deepseek-ai/DeepSeek-V3

# 可选：为两个子智能体分别指定模型（留空则沿用 MODEL_NAME）
RESEARCH_MODEL_NAME=
EDITOR_MODEL_NAME=

# 可选：本地 Whisper 模型规格（默认 medium）
WHISPER_MODEL_SIZE=medium

# 可选：LangSmith 追踪
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=reelcraft-studio
```

`code/0.ipynb` 的实验接口专用变量（`WP_API_KEY`、`WP_base_url`）由本地 `code/.env.notebook` 读取，该文件和正式服务的 `.env` 均不纳入版本控制。

### 4. 准备本地素材与模型

1. 将视频文件放到 `data/movie_data/`（支持 `.mp4` / `.mkv` / `.mov` / `.avi` / `.flv`），同名台词文件放到 `data/text_data/`（`.txt`）。
2. 将 `faster-whisper` 权重放到 `models/whisper/`（默认加载 `medium`）。

### 5. 启动服务

```bash
uvicorn code.api_server:app --host 127.0.0.1 --port 8000 --reload
```

启动后访问 `http://127.0.0.1:8000` 打开剪辑工作台。

---

## API 接口

| 方法   | 路径                       | 说明                                                                                                                    |
| :----- | :------------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/health`              | 服务健康检查                                                                                                            |
| `GET`  | `/api/movies`              | 本地媒体库列表与台词统计                                                                                                |
| `GET`  | `/api/outputs`             | `data/output/` 下的 MP4 / GIF 成品列表                                                                                  |
| `GET`  | `/api/plans`               | `code/agent_workspace/plans/` 下的剪辑计划列表                                                                          |
| `GET`  | `/api/download/{filename}` | 成品文件下载                                                                                                            |
| `POST` | `/api/chat/stream`         | SSE 流式对话接口（推送 `status` / `thought` / `tool_call` / `tool_result` / `media_created` / `plan_updated` / `done`） |
| `GET`  | `/media/{filename}`        | 静态媒体访问（支持 HTTP Range 拖动）                                                                                    |
