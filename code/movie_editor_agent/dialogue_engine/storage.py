## 	管理 SQLite 存储、缓存及断点续传

"""管理单句标注缓存、响应记录和断点续传。"""

import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from pydantic import ValidationError

from ..config import DATA_DIR
from .prompts import (
    PROMPT_VERSION,
    RETRY_HINT,
    SYSTEM_PROMPT,
    ParseResult,
    parse_response,
)
from .schema import DialogueAnnotation, DialogueInput


DB_PATH = DATA_DIR / "index" / "dialogue_annotations.sqlite"

logger = logging.getLogger(__name__)


def _json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnnotationConfig:
    model: str
    provider: str = "siliconflow"
    temperature: float = 0.0
    max_tokens: int = 2500

    @cached_property
    def profile_id(self) -> str:
        return _digest(
            {
                "revision": 1,
                "settings": {**asdict(self), "temperature": float(self.temperature)},
                "version": PROMPT_VERSION,
                "prompt": SYSTEM_PROMPT,
                "retry_hint": RETRY_HINT,
                "input": DialogueInput.model_json_schema(),
                "output": DialogueAnnotation.model_json_schema(),
            }
        )


def fingerprint(
    line: DialogueInput,
    config: AnnotationConfig,
) -> str:
    return _digest(
        [
            config.profile_id,
            line.model_dump(),
        ]
    )


def _init_tables(db: sqlite3.Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS annotations (
            uid TEXT NOT NULL,
            version TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            tag_json TEXT NOT NULL,
            PRIMARY KEY (uid, version, fingerprint)
        )
    """
    )

    db.execute(
        """
        CREATE TABLE IF NOT EXISTS annotation_responses (
            id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            version TEXT NOT NULL,
            settings_json TEXT NOT NULL,
            fingerprints_json TEXT NOT NULL,
            is_retry INTEGER NOT NULL,
            finish_reason TEXT,
            raw_text TEXT,
            notes_json TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER
        )
    """
    )


@contextmanager
def open_storage(
    path: Path = DB_PATH,
) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(path, timeout=15)

    try:
        _init_tables(db)
        yield db
    finally:
        db.close()


@dataclass
class CachePlan:
    cached: dict[str, DialogueAnnotation]
    pending: list[DialogueInput]


def load_cache(
    db: sqlite3.Connection,
    lines: list[DialogueInput],
    config: AnnotationConfig,
) -> CachePlan:
    if len({line.uid for line in lines}) != len(lines):
        raise ValueError("待标注列表中有重复 uid")

    cached = {}
    pending = []

    for line in lines:
        key = (
            line.uid,
            PROMPT_VERSION,
            fingerprint(line, config),
        )

        row = db.execute(
            """
            SELECT tag_json FROM annotations
            WHERE uid = ? AND version = ? AND fingerprint = ?
        """,
            key,
        ).fetchone()

        if row is not None:
            try:
                tag = DialogueAnnotation.model_validate_json(row[0])

                if tag.uid == line.uid:
                    cached[line.uid] = tag
                    continue
            except ValidationError:
                pass

            logger.warning("缓存格式或 UID 异常，重新标注 %s", line.uid)

        pending.append(line)

    return CachePlan(cached, pending)


def save_response(
    db: sqlite3.Connection,
    batch: list[DialogueInput],
    config: AnnotationConfig,
    *,
    raw: str | None,
    finish_reason: str | None,
    retry: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> ParseResult:
    result = parse_response(
        raw,
        batch,
        finish_reason=finish_reason,
    )

    keys = {line.uid: fingerprint(line, config) for line in batch}

    records = []

    for uid, tag in result.valid.items():
        if uid not in keys or tag.uid != uid:
            raise ValueError(f"标注 UID 与请求不一致 {uid}")

        records.append(
            (
                uid,
                PROMPT_VERSION,
                keys[uid],
                tag.model_dump_json(),
            )
        )

    with db:
        db.execute(
            """
            INSERT INTO annotation_responses (
                version, settings_json, fingerprints_json, is_retry,
                finish_reason, raw_text, notes_json, input_tokens, output_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                PROMPT_VERSION,
                _json(asdict(config)),
                _json(keys),
                int(retry),
                finish_reason,
                raw,
                _json(result.notes),
                input_tokens,
                output_tokens,
            ),
        )

        db.executemany(
            """
            INSERT INTO annotations (
                uid, version, fingerprint, tag_json
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(uid, version, fingerprint)
            DO UPDATE SET tag_json = excluded.tag_json
        """,
            records,
        )

    return result
