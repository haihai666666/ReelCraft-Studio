## 调用大模型进行异步语义标注

"""异步标注跨电影台词，按批保存并支持断点续传。"""

import asyncio
import logging
import os
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletion

from ..config import load_env
from .prompts import build_messages
from .schema import DialogueInput
from .storage import (
    DB_PATH,
    AnnotationConfig,
    load_cache,
    open_storage,
    save_response,
)


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
MAX_REPAIRS = 2


@dataclass
class RunStats:
    total: int
    cached: int
    saved: int = 0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    missing_usage: int = 0
    failed_uids: list[str] = field(default_factory=list)

    @property
    def completed(self) -> int:
        return self.cached + self.saved

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def _make_client(config: AnnotationConfig) -> AsyncOpenAI:
    if config.provider != "siliconflow":
        raise ValueError("当前标注器只配置了 siliconflow")

    load_env()

    key = os.getenv("SILICONFLOW_API_KEY")
    url = os.getenv("SILICONFLOW_BASE_URL")

    if not key or not url:
        raise ValueError("请检查 code/.env 中的 SiliconFlow 密钥和服务地址")

    return AsyncOpenAI(
        api_key=key,
        base_url=url,
        timeout=100.0,
        max_retries=0,
    )


async def _request(
    client: AsyncOpenAI,
    batch: list[DialogueInput],
    config: AnnotationConfig,
    stats: RunStats,
    *,
    repair: bool,
) -> tuple[ChatCompletion, bool]:
    messages = build_messages(batch, retry=repair)

    for attempt in range(MAX_ATTEMPTS):
        stats.requests += 1

        try:
            reply = await client.chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )

            return reply, repair or attempt > 0

        except (APIConnectionError, APIStatusError) as exc:
            if attempt + 1 == MAX_ATTEMPTS:
                raise

            delay = 2**attempt + random.random()

            if isinstance(exc, APIStatusError):
                code = exc.status_code

                if code not in (408, 409, 429) and code < 500:
                    raise

                hint = exc.response.headers.get("retry-after", "").strip()

                if hint:
                    if not hint.replace(".", "", 1).isdigit():
                        raise

                    delay = max(delay, float(hint))

                    if delay > 90:
                        raise

            logger.warning(
                "%s，%.1f 秒后重试",
                type(exc).__name__,
                delay,
            )

            await asyncio.sleep(delay)

    raise RuntimeError("请求次数配置无效")


async def _process_batch(
    client: AsyncOpenAI,
    db: sqlite3.Connection,
    batch: list[DialogueInput],
    config: AnnotationConfig,
    stats: RunStats,
    depth: int = 0,
) -> None:
    reply, retry = await _request(
        client,
        batch,
        config,
        stats,
        repair=depth > 0,
    )

    choice = reply.choices[0] if reply.choices else None
    reason = choice.finish_reason if choice else "empty"
    raw = choice.message.content if choice else None
    usage = reply.usage

    result = save_response(
        db,
        batch,
        config,
        raw=raw,
        finish_reason=reason,
        retry=retry,
        input_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else None,
    )

    stats.saved += len(result.valid)

    if usage:
        stats.input_tokens += usage.prompt_tokens
        stats.output_tokens += usage.completion_tokens
    else:
        stats.missing_usage += 1

    left = result.retry_rows

    print(
        f"完成 {stats.completed}/{stats.total} | "
        f"本批通过 {len(result.valid)}/{len(batch)} | "
        f"本轮已知 Token {stats.total_tokens}",
        flush=True,
    )

    if not left:
        return

    if (
        depth >= MAX_REPAIRS
        or reason not in ("stop", "length", "empty")
        or (reason == "length" and len(left) == 1)
    ):
        stats.failed_uids.extend(line.uid for line in left)
        return

    if reason == "length" and len(left) > 1:
        mid = len(left) // 2
        parts = [left[:mid], left[mid:]]
    else:
        parts = [left]

    for part in parts:
        await _process_batch(
            client,
            db,
            part,
            config,
            stats,
            depth + 1,
        )


async def annotate_lines(
    lines: list[DialogueInput],
    config: AnnotationConfig,
    *,
    db_path: Path = DB_PATH,
    batch_size: int = 16,
    concurrency: int = 4,
) -> RunStats:
    if batch_size < 1 or concurrency < 1:
        raise ValueError("批次大小和并发数必须大于 0")

    with open_storage(db_path) as db:
        plan = load_cache(db, lines, config)

        stats = RunStats(
            total=len(lines),
            cached=len(plan.cached),
        )

        pending = plan.pending

        print(
            f"共 {stats.total} 条，"
            f"命中缓存 {stats.cached} 条，"
            f"待标注 {len(pending)} 条"
        )

        if not pending:
            return stats

        gate = asyncio.Semaphore(concurrency)

        async with _make_client(config) as client:

            async def run_one(batch: list[DialogueInput]) -> None:
                async with gate:
                    await _process_batch(
                        client,
                        db,
                        batch,
                        config,
                        stats,
                    )

            async with asyncio.TaskGroup() as group:
                for start in range(0, len(pending), batch_size):
                    group.create_task(run_one(pending[start : start + batch_size]))

    return stats
