<div align="center">

<img src="frontend/logo.png" alt="ReelCraft Studio Logo" width="108" />

# ReelCraft Studio

**基于 DeepAgents + LangGraph + Faster-Whisper + FFmpeg 的多智能体影视剪辑工作台**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#快速开始)
[![DeepAgents](https://img.shields.io/badge/Framework-DeepAgents%20%26%20LangGraph-f59e0b)](#系统架构)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](#api-接口一览)
[![Faster-Whisper](https://img.shields.io/badge/ASR-Faster--Whisper-38bdf8)](#核心工具链)
[![FFmpeg](https://img.shields.io/badge/Media-FFmpeg%20%26%20FFprobe-a78bfa)](#核心工具链)

[🌐 项目主页（GitHub Pages）](https://haihai666666.github.io/ReelCraft-Studio/) · [🚀 快速开始](#快速开始) · [🏗️ 系统架构](#系统架构) · [🧰 核心工具链](#核心工具链)

</div>

---

## 项目简介

**ReelCraft Studio** 是一个面向本地电影素材库的 AI 智能剪辑系统。用户只需通过自然语言描述想要找的剧情、台词名场面、混剪节奏或表情包需求，系统即可自动调度由 **主导演**、**剧本考据员**、**剪辑执行师** 组成的多智能体团队：

1. **大纲粗定位 + 听音精校**：先检索台词库快速锁定大致区间，再调用本地 `faster-whisper` 对目标窗口执行词级/毫秒级语音听音校准，彻底避免台词文本漏字与“半句话腰斩”。
2. **剪辑计划落盘**：多片段混剪任务自动生成结构化分镜方案（`/plans/*.json`），包含入出点、台词依据、边界核查和叠化时长核算。
3. **自愈式 FFmpeg 执行**：自动完成单段精剪、多段 `xfade` 叠化转场混剪或高质量调色板 GIF 导出；遇到越界或参数异常时可根据错误反馈自动修正重试。
4. **暗黑影院级 Web 工作台**：基于 FastAPI + SSE 实时直播导演组协作过程，内置电影库面板、成品视频/GIF 内嵌影院预览、分镜时间轴检视与 SQLite 持久化多轮记忆。

---

## 核心特性

- **三角色多智能体协同（DeepAgents）**
  - **主导演（Coordinator）**：意图分流（日常问答不滥调工具 / 剪辑任务启动导演组流程）、任务编排、`/plans/` 分镜方案落盘与最终交付验收。
  - **剧本考据员（`script-researcher`）**：全片分场大纲浏览、台词关键词检索、上下文边界核查以及本地 Whisper 毫秒级听音精校。
  - **剪辑执行师（`video-editor`）**：FFprobe 元数据探测、精准裁剪、多片段 `xfade` 叠化拼接、高清表情包 GIF 导出与异常自愈。
- **两阶段精准时间戳定位**：稀疏台词文本粗定位（秒级）→ `transcribe_audio_window` 局部重听精校（毫秒级 + 静音停顿分句），首尾自然留白不串音。
- **SQLite 持久化多轮会话记忆**：基于 LangGraph `SqliteSaver`（WAL 模式），重启服务后仍可按 `thread_id` 恢复历史对话并继续追问微调剪辑。
- **零构建纯静态前端工作台**：[frontend/](frontend) 采用原生 HTML + CSS + ES Module JS 实现，支持 SSE 流式思考卡片、HTTP Range 视频拖动、成品画廊筛选与分镜计划 JSON/时间轴双视图。
- **安全边界与防死循环熔断**：虚拟文件系统沙箱隔离 + 路径穿越防护 + 连续无效路径访问熔断保护。

---

## 系统架构

```mermaid
flowchart LR
    U[用户自然语言需求] --> UI[ReelCraft Web 工作台<br/>frontend/ · HTML/CSS/JS]
    UI <-->|HTTP / SSE 流式推送| API[FastAPI 后端服务<br/>code/api_server.py]
    API --> COORD[🎬 主导演 Coordinator<br/>DeepAgents + SqliteSaver]

    COORD -->|task 委派考据| RES[🕵️ 剧本考据员<br/>script-researcher]
    COORD -->|方案落盘| PLANS[📋 虚拟工作区<br/>agent_workspace/plans/]
    COORD -->|task 委派剪辑| EDIT[✂️ 剪辑执行师<br/>video-editor]

    RES --> T1[台词库解析与检索<br/>transcript_tools.py]
    RES --> T2[本地听音毫秒精校<br/>faster-whisper · asr_tools.py]
    EDIT --> T3[FFmpeg / FFprobe 剪辑引擎<br/>video_tools.py]

    T1 --> DATA[(本地电影库与台词<br/>data/movie_data & text_data)]
    T2 --> DATA
    T3 --> OUT[🎬 MP4 / GIF 成品<br/>data/output/]
    OUT -->|/media & /api/download| UI
```

---

## 项目目录结构

```text
agent_project_Role_Play/
├── code/
│   ├── api_server.py                     # FastAPI + SSE 后端服务与静态资源挂载
│   ├── .env                              # 环境变量配置（已加入 .gitignore，请自行创建）
│   ├── 0.ipynb / 1_deepagent.ipynb       # 实验与调试 Notebook
│   ├── agent_workspace/                  # DeepAgent 虚拟工作区
│   │   ├── AGENTS.md                     # 智能体团队工作守则与持久记忆
│   │   └── plans/                        # 落盘的结构化 JSON 剪辑计划（含示例）
│   └── movie_editor_agent/               # 智能体核心包
│       ├── config.py                     # 路径管理、电影发现与 ChatOpenAI 工厂
│       ├── main_agent.py                 # 主导演构建、SqliteSaver 持久化与流式观测
│       ├── subagents.py                  # script-researcher / video-editor 定义
│       └── tools/
│           ├── transcript_tools.py       # 媒体库发现、全片大纲、台词检索与上下文
│           ├── asr_tools.py              # Faster-Whisper 局部窗口听音毫秒精校
│           └── video_tools.py            # FFprobe 探测、裁剪、xfade 混剪、GIF 导出
├── frontend/                             # 本地剪辑工作台前端（由 FastAPI 托管）
│   ├── index.html                        # 三栏暗黑剪辑台界面
│   ├── styles.css                        # Dark Cinema NLE 主题样式
│   ├── app.js                            # SSE 流式交互、画廊、弹窗与会话管理
│   ├── markdown.js                       # 轻量 Markdown 渲染器
│   └── logo.png / favicon.png            # 品牌图标
├── docs/                                 # GitHub Pages 静态项目展示主页
│   ├── index.html
│   ├── styles.css
│   ├── main.js
│   └── assets/
├── data/                                 # 本地运行时目录（已加入 .gitignore）
│   ├── movie_data/                       # 本地电影视频（.mp4/.mkv/.mov 等）
│   ├── text_data/                        # 同名台词文本（.txt）
│   ├── output/                           # 剪辑生成的 MP4 / GIF 成品
│   └── memory_data/                      # LangGraph checkpoints.sqlite
├── models/                               # 本地 Whisper 模型权重（已加入 .gitignore）
├── requirements.txt                      # 核心依赖清单
└── .gitignore
```

---

## 核心工具链

| 所属模块 | 工具名 | 负责角色 | 功能与边界说明 |
| :--- | :--- | :--- | :--- |
| `transcript_tools.py` | `list_movies` | 主导演 / 双子智能体 | 扫描本地媒体库，列出可用影片及音视频/台词就绪状态 |
| `transcript_tools.py` | `get_movie_outline` | `script-researcher` | 按每 10 分钟切片生成全片分场概览（高频角色 + 首中尾代表台词） |
| `transcript_tools.py` | `search_dialogue` | `script-researcher` | 按关键词/说话人检索台词并定位粗略时间戳 |
| `transcript_tools.py` | `get_dialogue_context` | `script-researcher` | 回溯目标时间点前后连续对话，核查场次边界 |
| `asr_tools.py` | `transcribe_audio_window` | `script-researcher` | 调用本地 `faster-whisper` 对目标区间（上限 120s）执行词级听音精校，CUDA 优先、自动降级 CPU |
| `video_tools.py` | `get_video_info` | `video-editor` | 调用 `ffprobe` 获取分辨率、帧率、编码与总时长 |
| `video_tools.py` | `cut_video_clip` | `video-editor` | 精准裁剪单段 MP4（单段上限 45s，支持音画对齐） |
| `video_tools.py` | `concat_video_clips` | `video-editor` | 多段素材拼接，支持 `xfade` 叠化转场及精确成片时长核算 |
| `video_tools.py` | `export_gif` | `video-editor` | 双遍调色板优化导出高质量 GIF 表情包（上限 15s） |

---

## 快速开始

### 1. 环境准备

- **Python 3.11+**
- **FFmpeg & FFprobe**（需加入系统 `PATH`，终端执行 `ffmpeg -version` 与 `ffprobe -version` 可正常返回）
- *(可选)* NVIDIA GPU + CUDA 环境（用于加速本地 `faster-whisper` 听音精校；无 GPU 时自动降级为 CPU `int8` 模式）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

> 若希望在 NVIDIA GPU（CUDA 12）下加速本地 `faster-whisper` 听音精校，可额外安装 `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`（无 GPU 时会自动降级为 CPU `int8` 模式）。

### 3. 配置环境变量

在 `code/` 目录下新建 `.env` 文件（已在 `.gitignore` 中排除，切勿提交到公开仓库）：

```env
# 必填：OpenAI 兼容接口（默认使用 SiliconFlow 配置键名）
SILICONFLOW_API_KEY=your_api_key_here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
MODEL_NAME=deepseek-ai/DeepSeek-V3

# 可选：为两个子智能体分别指定不同模型（不填则继承 MODEL_NAME）
RESEARCH_MODEL_NAME=
EDITOR_MODEL_NAME=

# 可选：本地 Whisper 模型规格（默认 medium，需提前下载到 models/whisper/）
WHISPER_MODEL_SIZE=medium

# 可选：LangSmith 链路追踪
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=reelcraft-studio
```

### 4. 准备本地媒体库与语音模型

1. 将本地电影文件放入 `data/movie_data/`（例如 `夏洛特烦恼.mp4`），将同名台词文本放入 `data/text_data/`（例如 `夏洛特烦恼.txt`）。
2. 将 `faster-whisper` 模型权重准备到 `models/whisper/`（首次下载可通过 `HF_ENDPOINT=https://hf-mirror.com` 加速，默认加载 `medium` 模型）。

### 5. 启动工作台

在项目根目录执行：

```bash
uvicorn code.api_server:app --host 127.0.0.1 --port 8000 --reload
```

打开浏览器访问 `http://127.0.0.1:8000` 即可进入 **ReelCraft Studio** 剪辑工作台。

---

## API 接口一览

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/health` | 后端健康检查 |
| `GET` | `/api/movies` | 获取本地电影库清单及台词统计 |
| `GET` | `/api/outputs` | 获取 `data/output/` 下已生成的 MP4 / GIF 成品列表 |
| `GET` | `/api/plans` | 获取 `code/agent_workspace/plans/` 下落盘的分镜剪辑计划 |
| `GET` | `/api/download/{filename}` | 成品文件安全下载 |
| `POST` | `/api/chat/stream` | SSE 流式对话接口，实时推送 `status` / `thought` / `tool_call` / `tool_result` / `media_created` / `plan_updated` / `done` 事件 |
| `GET` | `/media/{filename}` | 静态媒体访问（支持 HTTP Range 拖动进度条） |

---

## GitHub Pages 项目主页说明

本项目已在 [docs/](docs) 目录内置一套纯静态单页项目主页（零构建 HTML + CSS + JS），启用方式如下：

1. 将仓库推送到 GitHub（需为 **Public** 仓库）。
2. 进入仓库 **Settings → Pages**。
3. **Build and deployment → Source** 选择 **Deploy from a branch**。
4. Branch 选择 `main`，目录选择 **`/docs`**，点击 **Save**。
5. 等待 1~2 分钟，即可通过 [https://haihai666666.github.io/ReelCraft-Studio/](https://haihai666666.github.io/ReelCraft-Studio/) 访问项目主页。
