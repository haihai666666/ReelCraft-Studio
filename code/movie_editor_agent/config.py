"""Paths, environment loading, movie discovery, and LLM client factory."""

from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

CODE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = CODE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MOVIE_DATA_DIR = DATA_DIR / "movie_data"
TEXT_DATA_DIR = DATA_DIR / "text_data"
OUTPUT_DIR = DATA_DIR / "output"
WORKSPACE_DIR = CODE_DIR / "agent_workspace"
MEMORY_DIR = DATA_DIR / "memory_data"

ENV_PATH = CODE_DIR / ".env"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv"}


def ensure_directories() -> None:
    """Ensure runtime output and agent workspace directories exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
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


def build_chat_model(
    model_override: str | None = None,
    temperature: float = 0.2,
) -> ChatOpenAI:
    """Construct a LangChain ChatOpenAI instance using code/.env settings."""
    load_env()
    api_key = os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("SILICONFLOW_BASE_URL")
    model_name = model_override or os.getenv("MODEL_NAME")

    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY，请检查 code/.env 配置。")
    if not model_name:
        raise ValueError("未检测到 MODEL_NAME，请检查 code/.env 配置。")

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        use_responses_api=False,  # 强制走标准 /chat/completions 接口，兼容性最稳
        max_retries=3,  # 遇到 503 或瞬时抖动时自动重试，不直接崩盘
        timeout=120,  # 避免复杂推理单步耗时过长触发超时
    )
