"""读取电影台词，预览或执行语义标注任务。"""

import argparse
import asyncio
import sqlite3
import sys
import time
from contextlib import closing
from math import ceil
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


from movie_editor_agent.config import DATA_DIR
from movie_editor_agent.dialogue_engine import DialogueInput
from movie_editor_agent.dialogue_engine.annotator import (
    RunStats,
    annotate_lines,
)
from movie_editor_agent.dialogue_engine.storage import (
    DB_PATH,
    AnnotationConfig,
    load_cache,
)

LINES_DB = DATA_DIR / "index" / "movie_lines.sqlite"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V3"


def positive_int(value: str) -> int:
    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")

    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="跨电影台词语义标注")

    parser.add_argument(
        "--movie",
        help="按完整片名筛选",
    )

    parser.add_argument(
        "--limit",
        type=positive_int,
        help="选取前 N 条，含已缓存台词",
    )

    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=16,
    )

    parser.add_argument(
        "--concurrency",
        type=positive_int,
        default=4,
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--cache-db",
        type=Path,
        default=DB_PATH,
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--dry-run",
        action="store_false",
        dest="execute",
        help="只读预览",
    )

    mode.add_argument(
        "--execute",
        action="store_true",
        help="调用 API 并保存标注",
    )

    parser.set_defaults(execute=False)

    return parser.parse_args()


def read_only(path: Path) -> sqlite3.Connection:
    uri = path.resolve().as_uri() + "?mode=ro"

    return sqlite3.connect(
        uri,
        uri=True,
        timeout=15,
    )


def read_lines(
    movie: str | None,
    limit: int | None,
) -> list[DialogueInput]:
    sql = """
        SELECT
            line_uid AS uid,
            text,

            CASE WHEN gap_before_sec BETWEEN 0 AND 3
                 THEN LAG(text) OVER w
            END AS prev,

            CASE WHEN gap_after_sec BETWEEN 0 AND 3
                 THEN LEAD(text) OVER w
            END AS next

        FROM movie_lines

        WHERE (? IS NULL OR movie_name = ?)

        WINDOW w AS (
            PARTITION BY movie_name
            ORDER BY start_sec, line_uid
        )

        ORDER BY movie_name, start_sec, line_uid

        LIMIT ?
    """

    params = (
        movie,
        movie,
        limit if limit is not None else -1,
    )

    with closing(read_only(LINES_DB)) as db:
        db.row_factory = sqlite3.Row

        return [
            DialogueInput.model_validate(dict(row)) for row in db.execute(sql, params)
        ]


def preview(
    lines: list[DialogueInput],
    config: AnnotationConfig,
    cache_db: Path,
    batch_size: int,
) -> None:
    hits = 0

    if cache_db.exists():
        with closing(read_only(cache_db)) as db:
            hits = len(load_cache(db, lines, config).cached)

    pending = len(lines) - hits

    print(f"选中 {len(lines)} 条，" f"命中 {hits} 条，" f"待标注 {pending} 条")

    print(f"预计首轮请求 {ceil(pending / batch_size)} 次，" f"不含重试和拆批")

    print("只读预览完成，未调用 API")


def show_summary(
    stats: RunStats,
    seconds: float,
) -> None:
    print(
        f"完成 {stats.completed}/{stats.total}，"
        f"缓存 {stats.cached}，"
        f"新增 {stats.saved}"
    )

    print(f"本轮请求 {stats.requests} 次，" f"耗时 {seconds:.2f} 秒")

    if stats.saved and seconds > 0:
        print(f"新增标注速度 " f"{stats.saved / seconds:.2f} 条/秒")

    print(
        f"已知 Token 输入 {stats.input_tokens}，"
        f"输出 {stats.output_tokens}，"
        f"合计 {stats.total_tokens}"
    )

    if stats.missing_usage:
        print(f"另有 {stats.missing_usage} 个响应没有提供用量")

    if stats.failed_uids:
        print(f"未通过 {len(stats.failed_uids)} 条，" f"前 10 个 UID")

        print("、".join(stats.failed_uids[:10]))


def main() -> int:
    args = parse_args()

    cache_db = args.cache_db.expanduser().resolve()

    if cache_db.exists() and cache_db.samefile(LINES_DB):
        raise ValueError("标注缓存和原始台词库不能是同一个文件")

    lines = read_lines(
        args.movie,
        args.limit,
    )

    if not lines:
        raise ValueError("没有匹配的台词，请检查片名或原始台词库")

    config = AnnotationConfig(
        model=args.model,
    )

    print(f"范围 {args.movie or '全部电影'}，" f"模型 {config.model}")

    print(
        f"每批 {args.batch_size} 条，" f"并发 {args.concurrency}，" f"缓存 {cache_db}"
    )

    if not args.execute:
        preview(
            lines,
            config,
            cache_db,
            args.batch_size,
        )
        return 0

    start = time.perf_counter()

    stats = asyncio.run(
        annotate_lines(
            lines,
            config,
            db_path=cache_db,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
        )
    )

    show_summary(
        stats,
        time.perf_counter() - start,
    )

    return 3 if stats.failed_uids else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except KeyboardInterrupt:
        print(
            "任务已中断，已提交的标注可在下次复用",
            file=sys.stderr,
        )
        raise SystemExit(130)

    except ExceptionGroup as group:
        error = group.exceptions[0]
        status = getattr(error, "status_code", None)

        print(
            f"批次中止，首个异常 {type(error).__name__}，" f"状态码 {status}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    except (OSError, ValueError, sqlite3.Error) as exc:
        print(
            f"任务未完成，{exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
