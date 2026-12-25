"""Paths, environment loading, movie discovery, and LLM client factory."""

from __future__ import annotations
from collections import deque
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

CODE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = CODE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MOVIE_DATA_DIR = DATA_DIR / "movie_data"
TEXT_DATA_DIR = DATA_DIR / "text_data"
BGM_DATA_DIR = DATA_DIR / "bgm_data"
OUTPUT_DIR = DATA_DIR / "output"
WORKSPACE_DIR = CODE_DIR / "agent_workspace"
MEMORY_DIR = DATA_DIR / "memory_data"
LOGS_DIR = DATA_DIR / "logs"

ENV_PATH = CODE_DIR / ".env"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"}


def ensure_directories() -> None:
    """Ensure runtime output and agent workspace directories exist."""
    BGM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (WORKSPACE_DIR / "plans").mkdir(parents=True, exist_ok=True)


def load_env() -> None:
    """Load environment variables from code/.env."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)


@dataclass(frozen=True)
class MovieAsset:
    """Represents a movie and its paired video/transcript paths."""

    name: str
    video_path: Path | None
    transcript_path: Path | None


def discover_movies() -> dict[str, MovieAsset]:
    """Scan movie_data/ and text_data/ to build an index of available movies."""
    videos: dict[str, Path] = {}
    if MOVIE_DATA_DIR.exists():
        for p in sorted(MOVIE_DATA_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                videos[p.stem] = p

    transcripts: dict[str, Path] = {}
    if TEXT_DATA_DIR.exists():
        for p in sorted(TEXT_DATA_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() == ".txt":
                transcripts[p.stem] = p

    all_names = sorted(set(videos) | set(transcripts))
    return {
        name: MovieAsset(
            name=name,
            video_path=videos.get(name),
            transcript_path=transcripts.get(name),
        )
        for name in all_names
    }


def resolve_movie(movie_name: str) -> MovieAsset:
    """Resolve a user-supplied movie name (supporting exact or partial matches)."""
    movies = discover_movies()
    if not movies:
        raise FileNotFoundError(
            f"媒体库为空，未在 {MOVIE_DATA_DIR} 或 {TEXT_DATA_DIR} 发现任何电影文件。"
        )

    cleaned = movie_name.strip().strip("《》\"'")
    for ext in (*VIDEO_EXTENSIONS, ".txt"):
        if cleaned.lower().endswith(ext):
            cleaned = cleaned[: -len(ext)]

    if cleaned in movies:
        return movies[cleaned]

    partial = [m for name, m in movies.items() if cleaned and cleaned in name]
    if len(partial) == 1:
        return partial[0]

    available = ", ".join(movies.keys())
    if len(partial) > 1:
        matched = ", ".join(m.name for m in partial)
        raise ValueError(
            f"电影名 '{movie_name}' 匹配到多部影片 ({matched})，请提供更准确的名称。"
        )
    raise ValueError(f"未找到电影 '{movie_name}'。当前媒体库可用影片: [{available}]")


def discover_bgms() -> dict[str, Path]:
    """扫描 data/bgm_data/ 下所有可用 BGM，返回 {去后缀名: 文件路径}。"""
    bgms: dict[str, Path] = {}
    if BGM_DATA_DIR.exists():
        for p in sorted(BGM_DATA_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                bgms[p.stem] = p
    return bgms


def resolve_bgm(bgm_name: str) -> tuple[str, Path]:
    """解析用户或 Agent 传入的 BGM 名称（支持去后缀、忽略大小写、唯一模糊匹配）。"""
    bgms = discover_bgms()
    if not bgms:
        raise FileNotFoundError(
            f"BGM 曲库为空，请先将音频文件放入 {BGM_DATA_DIR}。"
        )

    cleaned = bgm_name.strip().strip("《》\"'")
    for ext in AUDIO_EXTENSIONS:
        if cleaned.lower().endswith(ext):
            cleaned = cleaned[: -len(ext)]
            break

    lower_map = {name.lower(): (name, path) for name, path in bgms.items()}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]

    partial = [
        (name, path)
        for name, path in bgms.items()
        if cleaned and cleaned.lower() in name.lower()
    ]
    if len(partial) == 1:
        return partial[0]

    available = ", ".join(bgms.keys())
    if len(partial) > 1:
        matched = ", ".join(name for name, _ in partial)
        raise ValueError(
            f"BGM 名 '{bgm_name}' 匹配到多首音频 ({matched})，请提供更准确的名称。"
        )
    raise ValueError(f"未找到 BGM '{bgm_name}'。当前可用 BGM: [{available}]")


@dataclass(frozen=True)
class MashupBGM:
    name: str
    path: Path
    start_sec: float
    volume: float
    ducking: bool

    def plan_settings(self) -> dict:
        return {
            "name": self.name,
            "start_sec": self.start_sec,
            "volume": self.volume,
            "ducking": self.ducking,
        }


def resolve_mashup_bgm(
    name: str,
    *,
    saved: dict | None = None,
    start_sec: float | None = None,
    volume: float | None = None,
    ducking: bool | None = None,
) -> MashupBGM | None:
    """保存和渲染共用。优先采用本次参数，其次沿用同曲计划，最后使用曲目默认值。"""
    settings = saved if isinstance(saved, dict) else {}
    saved_name = str(settings.get("name") or "").strip()
    requested = (name or "").strip() or saved_name
    if requested.casefold() in {"", "none", "null", "无"}:
        return None

    canonical, path = resolve_bgm(requested)
    if (name or "").strip() and canonical.casefold() != saved_name.casefold():
        settings = {}

    # 0 秒和 False 均是有效的用户选择。仅在未传值时继承。
    default_start = 8.95 if canonical.casefold() == "loser_bgm" else 0.0
    start = float(start_sec if start_sec is not None else settings.get("start_sec", default_start))
    gain = float(volume if volume is not None else settings.get("volume", 0.24))
    duck = ducking if ducking is not None else settings.get("ducking", False)
    if not math.isfinite(start) or start < 0:
        raise ValueError("BGM 切入点必须是非负的有限秒数。")
    if not math.isfinite(gain):
        raise ValueError("BGM 音量必须是有限数值。")
    return MashupBGM(canonical, path, start, round(max(0.05, min(0.5, gain)), 3), bool(duck))


class SiliconFlowChatOpenAI(ChatOpenAI):
    """兼容 SiliconFlow / GLM 思考模型的 ChatOpenAI 子类。

    修复两个流式兼容性问题：
    1. SiliconFlow 流式接口在每个 chunk 上都重复携带累计 usage，导致 LangChain 合并 chunk 时
       将 token 数累加膨胀数百倍，进而误触发 deepagents 的 SummarizationMiddleware；
       此处仅在流结束的最终 chunk 保留一次真实 usage。
    2. 标准 ChatOpenAI 会静默丢弃流式 delta 中的 reasoning_content 字段；
       此处将其透传到 AIMessageChunk.additional_kwargs["reasoning_content"]，
       使前端可实时逐字显示深度思考过程，并完整记录到本地轨迹日志。
    """

    _seen_usage_chunk_ids: deque[str] = PrivateAttr(
        default_factory=lambda: deque(maxlen=256)
    )

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        reasoning_delta = ""
        chunk_for_super = chunk

        if isinstance(chunk, dict):
            choices = chunk.get("choices") or []
            finish_reason = None
            if choices and isinstance(choices[0], dict):
                finish_reason = choices[0].get("finish_reason")
                delta = choices[0].get("delta")
                if isinstance(delta, dict):
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(rc, str) and rc:
                        reasoning_delta = rc

            raw_usage = chunk.get("usage")
            if raw_usage is not None:
                is_intermediate = bool(choices) and finish_reason is None
                has_real_usage = isinstance(raw_usage, dict) and any(
                    int(raw_usage.get(k, 0) or 0) > 0
                    for k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "input_tokens",
                        "output_tokens",
                    )
                )
                chunk_id = str(chunk.get("id") or "")
                duplicate_usage = bool(
                    chunk_id and chunk_id in self._seen_usage_chunk_ids
                )

                if is_intermediate or not has_real_usage or duplicate_usage:
                    chunk_for_super = {
                        k: v for k, v in chunk.items() if k != "usage"
                    }
                elif chunk_id:
                    self._seen_usage_chunk_ids.append(chunk_id)

        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk_for_super,
            default_chunk_class,
            base_generation_info,
        )
        if generation_chunk is None:
            return None

        if reasoning_delta:
            msg = generation_chunk.message
            if isinstance(msg.additional_kwargs, dict):
                if not msg.additional_kwargs.get("reasoning_content"):
                    msg.additional_kwargs["reasoning_content"] = reasoning_delta

        return generation_chunk

    def _create_chat_result(
        self,
        response: Any,
        generation_info: dict | None = None,
    ) -> Any:
        result = super()._create_chat_result(response, generation_info)
        try:
            choices = (
                response.get("choices")
                if isinstance(response, dict)
                else getattr(response, "choices", None)
            )
            if choices and result and getattr(result, "generations", None):
                for choice, gen in zip(choices, result.generations):
                    msg_obj = (
                        choice.get("message")
                        if isinstance(choice, dict)
                        else getattr(choice, "message", None)
                    )
                    rc = None
                    if isinstance(msg_obj, dict):
                        rc = msg_obj.get("reasoning_content") or msg_obj.get("reasoning")
                    elif msg_obj is not None:
                        rc = getattr(msg_obj, "reasoning_content", None)
                        if not rc:
                            extra = getattr(msg_obj, "model_extra", None) or {}
                            if isinstance(extra, dict):
                                rc = extra.get("reasoning_content") or extra.get("reasoning")
                    if isinstance(rc, str) and rc:
                        if isinstance(gen.message.additional_kwargs, dict):
                            gen.message.additional_kwargs.setdefault("reasoning_content", rc)
        except Exception:
            pass
        return result

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        try:
            messages = self._convert_input(input_).to_messages()
        except Exception:
            return payload

        payload_msgs = payload.get("messages")
        if not isinstance(payload_msgs, list) or len(payload_msgs) != len(messages):
            return payload

        # 仅在当前最新一轮用户对话内回传 assistant 的 reasoning_content，
        # 既满足 DeepSeek-V3.2 / SiliconFlow 思考+工具调用的连续性协议，又避免历史轮次浪费上下文
        last_human_idx = -1
        for idx, m in enumerate(messages):
            if isinstance(m, HumanMessage):
                last_human_idx = idx

        for idx in range(last_human_idx + 1, len(messages)):
            src_msg = messages[idx]
            p_msg = payload_msgs[idx]
            if (
                isinstance(src_msg, AIMessage)
                and isinstance(p_msg, dict)
                and p_msg.get("role") == "assistant"
            ):
                rc = (src_msg.additional_kwargs or {}).get("reasoning_content")
                if isinstance(rc, str) and rc:
                    p_msg["reasoning_content"] = rc

        return payload


_SILICONFLOW_THINKING_MODEL_MARKERS = (
    "glm-4.5",
    "glm-4.6",
    "glm-4.7",
    "glm-5",
    "qwen3",
    "deepseek-v3.1",
    "deepseek-v3.2",
    "hunyuan-a13b",
)


def _supports_siliconflow_thinking(model_name: str, base_url: str | None) -> bool:
    """判断当前是否为支持 enable_thinking / thinking_budget 的 SiliconFlow 混合思考模型。"""
    if not base_url or "siliconflow" not in base_url.lower():
        return False
    lower_name = model_name.lower()
    return any(marker in lower_name for marker in _SILICONFLOW_THINKING_MODEL_MARKERS)


def build_chat_model(
    model_override: str | None = None,
    temperature: float | None = None,
    enable_thinking: bool = False,
    thinking_budget: int | None = None,
    max_tokens: int = 8192,
) -> ChatOpenAI:
    """Construct a LangChain ChatOpenAI instance using code/.env settings.

    注意：严禁对影视剪辑 Agent 设置 frequency_penalty > 0，否则长上下文中高频重复的
    时间戳数字与 JSON 键名会被累计扣分封杀，导致模型退化为输出省略号或 null。
    """
    load_env()
    api_key = os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("SILICONFLOW_BASE_URL")
    model_name = model_override or os.getenv("MODEL_NAME")

    if not api_key:
        raise ValueError("未检测到 SILICONFLOW_API_KEY，请检查 code/.env 配置。")
    if not model_name:
        raise ValueError("未检测到 MODEL_NAME，请检查 code/.env 配置。")

    effective_temp = (
        (0.6 if enable_thinking else 0.2) if temperature is None else temperature
    )
    effective_max_tokens = max_tokens
    if enable_thinking and thinking_budget is not None:
        # 确保总输出上限足够覆盖思考预算 + 完整回复/工具调用 JSON，防止正文被截断
        effective_max_tokens = max(max_tokens, int(thinking_budget) + 2048)

    extra_body: dict[str, Any] = {}
    if _supports_siliconflow_thinking(model_name, base_url):
        extra_body["enable_thinking"] = bool(enable_thinking)
        if enable_thinking and thinking_budget is not None:
            extra_body["thinking_budget"] = int(thinking_budget)

    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "base_url": base_url,
        "temperature": effective_temp,
        "max_tokens": effective_max_tokens,
        "use_responses_api": False,  # 强制走标准 /chat/completions 接口，兼容性最稳
        "max_retries": 3,  # 遇到 503 或瞬时抖动时自动重试，不直接崩盘
        "timeout": 120,  # 避免复杂推理单步耗时过长触发超时
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    return SiliconFlowChatOpenAI(**kwargs)
