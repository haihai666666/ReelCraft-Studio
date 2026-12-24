## 	召回可以衔接的下一句台词

"""跨电影对白的素材读取与召回索引。"""

import csv
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..config import DATA_DIR
from .schema import DialogueAnnotation, DialogueInput
from .storage import DB_PATH, AnnotationConfig, load_cache

INDEX_DIR = DATA_DIR / "index"

KeywordKind = Literal["原词", "提炼"]

_TRANSLATE = str.maketrans(
    "脫嗎這個來誰說麼為",
    "脱吗这个来谁说么为",
)


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.translate(_TRANSLATE).casefold())


def line_key(movie: str, text: str) -> tuple[str, str] | None:
    """同一部电影中，标准化后相同的台词只能使用一次。"""
    normalized = _plain(text)
    return (movie, normalized) if normalized else None


def needs_timing_check(text: str, duration: float) -> bool:
    """根据汉字数量与时长筛查疑似异常的切点。"""
    count = len(re.findall(r"[\u4e00-\u9fff]", text))
    return count > 12 * duration


@dataclass(frozen=True)
class DialogueLine:
    movie_name: str
    text: str
    start_sec: float
    end_sec: float
    tag: DialogueAnnotation

    @property
    def uid(self) -> str:
        return self.tag.uid


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split("、") if part.strip()]


def _sample_tag(row: dict[str, str]) -> DialogueAnnotation:
    return DialogueAnnotation(
        uid=row["uid"],
        acts=_split(row["行为"]),
        question_mode=row["问句模式"],
        asks=_split(row["原始询问"]),
        answers=_split(row["原始回答"]),
        keywords=_split(row["关键词"]),
        completeness=row["原始完整性"],
        review_reasons=_split(row["复核原因"]),
    )


def load_sample_lines() -> list[DialogueLine]:
    path = INDEX_DIR / "bench_33d" / "tags_192.csv"
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"
    sql = """
        SELECT movie_name, text, start_sec, end_sec
        FROM movie_lines
        WHERE line_uid = ?
    """
    lines = []
    with path.open(encoding="utf-8-sig", newline="") as file, closing(
        sqlite3.connect(uri, uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        for row in csv.DictReader(file):
            tag = _sample_tag(row)
            source = db.execute(sql, (tag.uid,)).fetchone()
            if source is None or source["text"] != row["text"]:
                raise ValueError(f"找不到对应原句或原文已变化 {tag.uid}")
            if source["end_sec"] <= source["start_sec"]:
                raise ValueError(f"台词时间异常 {tag.uid}")
            lines.append(DialogueLine(tag=tag, **dict(source)))
    return lines


def keyword_kind(text: str, word: str) -> KeywordKind | None:
    text = text.translate(_TRANSLATE)
    word = word.translate(_TRANSLATE)
    if not word:
        return None
    if word in text:
        return "原词"
    for i in range(1, len(word)):
        for gap in ("了", "过", "着", "个", "了一", "一下"):
            if word[:i] + gap + word[i:] in text:
                return "提炼"
    return None


@dataclass
class DialogueIndex:
    by_uid: dict[str, DialogueLine] = field(default_factory=dict)
    by_act: dict[str, set[str]] = field(default_factory=dict)
    by_answer: dict[str, set[str]] = field(default_factory=dict)
    by_keyword: dict[str, dict[str, KeywordKind]] = field(default_factory=dict)
    words: dict[str, set[str]] = field(default_factory=dict)
    vectors: dict[str, np.ndarray] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


def _expand(index: DialogueIndex) -> None:
    chars = defaultdict(set)
    for uid, line in index.by_uid.items():
        text = _plain(line.text)
        for char in set(line.text.translate(_TRANSLATE)):
            chars[char].add(uid)
        if re.search(r"^(我(们)?(就是)?(想|要(?!是)|打算)|为了)|找你(商量|聊)", text):
            index.by_answer.setdefault("来意", set()).add(uid)

    for word, hits in index.by_keyword.items():
        if len(word) >= 2:
            for uid in chars[word[0]] & chars[word[-1]]:
                kind = keyword_kind(index.by_uid[uid].text, word)
                if kind:
                    hits[uid] = kind
        for uid in hits:
            index.words.setdefault(uid, set()).add(word)


def _load_vectors(index: DialogueIndex) -> None:
    path = INDEX_DIR / "embeddings.npz"
    if not path.is_file():
        return
    with np.load(path, allow_pickle=False) as bank:
        ids = bank["line_uids"].tolist()
        matrix = bank["vectors"]
        for uid, vec in zip(ids, matrix, strict=True):
            if uid in index.by_uid and np.isfinite(vec).all():
                index.vectors[uid] = vec.copy()


def build_index(
    lines: list[DialogueLine],
    *,
    use_vectors: bool = True,
) -> DialogueIndex:
    index = DialogueIndex()
    for line in lines:
        uid = line.uid
        if uid in index.by_uid:
            raise ValueError(f"重复的台词 UID {uid}")
        index.by_uid[uid] = line
        for act in line.tag.acts:
            index.by_act.setdefault(act, set()).add(uid)
        for topic in line.tag.answers:
            if topic != "其他":
                index.by_answer.setdefault(topic, set()).add(uid)
        for word in line.tag.keywords:
            word = word.translate(_TRANSLATE)
            kind = keyword_kind(line.text, word)
            if kind is not None:
                index.by_keyword.setdefault(word, {})[uid] = kind
    _expand(index)
    if use_vectors:
        _load_vectors(index)
    return index


@dataclass(frozen=True)
class Candidate:
    line: DialogueLine
    score: float
    reasons: tuple[str, ...]


_REPLIES = {
    "命令": ("拒绝", "挑衅", "质疑", "认同"),
    "请求": ("拒绝", "认同", "质疑", "调侃"),
    "威胁": ("挑衅", "反击", "拒绝", "请求"),
    "挑衅": ("反击", "挑衅", "威胁", "命令"),
    "质疑": ("否认", "解释", "认同", "反击"),
    "反击": ("命令", "挑衅", "否认"),
    "拒绝": ("质疑", "威胁", "请求"),
    "否认": ("质疑", "调侃", "命令"),
    "调侃": ("否认", "反击", "调侃"),
    "评价": ("认同", "否认", "质疑"),
    "陈述": ("质疑", "认同", "否认", "评价"),
    "解释": ("认同", "质疑", "否认"),
    "认同": ("评价", "调侃", "命令"),
    "回答": ("质疑", "认同", "评价"),
}


def _answer_score(
    topic: str,
    q: str,
    b: DialogueLine,
) -> float:
    text = _plain(b.text)
    if b.tag.question_mode != "非问句":
        return 0
    if topic == "身份":
        if q.startswith(("他", "她")):
            if not text.startswith(q[0]):
                return 0
        elif text.startswith(("你", "您", "他", "她")):
            return 0
    if topic == "去向" and re.search(r"找[你您他她]", text):
        return 7
    if topic == "来意" and topic not in b.tag.answers:
        return 7
    return 9


def _routes(index: DialogueIndex, a: DialogueLine, playful: bool):
    pool = defaultdict(dict)

    def add(uid, channel, points, reason):
        old = pool[uid].get(channel)
        if old is None or points > old[0]:
            pool[uid][channel] = (points, reason)

    for word in sorted(index.words.get(a.uid, ())):
        hits = index.by_keyword[word]
        weak = len(word) == 1 or word in {"就是", "不是", "可以", "没有", "到底"}
        for uid, kind in hits.items():
            points = 3 if weak else 7 + 0.4 * min(len(word), 4)
            if "提炼" in (hits[a.uid], kind):
                points -= 0.5
            add(uid, "接龙", points, f"接龙「{word}」{hits[a.uid]}→{kind}")

    q = _plain(a.text)
    mode = a.tag.question_mode
    rhetorical = mode == "反问" or q.startswith(("难道", "你以为"))
    yes_no = mode == "确认" or (mode == "真实询问" and q.endswith("吗"))
    if mode == "真实询问" and not (rhetorical or yes_no):
        for topic in a.tag.asks:
            for uid in index.by_answer.get(topic, ()):
                b = index.by_uid[uid]
                points = _answer_score(topic, q, b)
                if points:
                    why = f"问答·{topic}" if topic in b.tag.answers else "推测来意"
                    add(uid, "问答", points, why)

    for act in a.tag.acts:
        for pos, reply in enumerate(_REPLIES.get(act, ())):
            for uid in index.by_act.get(reply, ()):
                add(uid, "回应", 5.5 - 0.35 * pos, f"{act}→{reply}")

    if playful and "命令" in a.tag.acts:
        stop = ("站住", "别动", "不许动", "别走", "别跑")
        go = ("快走", "快跑", "赶紧走", "滚开")
        opposite = ()
        if q.startswith(stop):
            opposite = go
        elif q.startswith(go):
            opposite = stop
        for uid in index.by_act.get("命令", ()):
            if _plain(index.by_uid[uid].text).startswith(opposite):
                add(uid, "回应", 8, "反向命令")

    if yes_no or rhetorical:
        for act in ("认同", "否认"):
            for uid in index.by_act.get(act, ()):
                size = len(_plain(index.by_uid[uid].text))
                if size <= 5:
                    twist = playful and rhetorical and act == "认同"
                    points = (9 if twist else 6.5) + (0.4 if size <= 2 else 0)
                    add(
                        uid,
                        "回应",
                        points,
                        "反问→认同" if twist else f"短回应·{act}",
                    )
    return pool


def recall_next(
    index: DialogueIndex,
    source_uid: str,
    *,
    top_k: int = 5,
    used_uids: set[str] | None = None,
    playful: bool = True,
    max_per_movie: int = 2,
) -> list[Candidate]:
    if top_k < 1 or max_per_movie < 1:
        raise ValueError("候选数量和单片上限必须为正")

    a = index.by_uid[source_uid]
    used = set(used_uids or ()) | {source_uid}
    seen = {
        line_key(index.by_uid[u].movie_name, index.by_uid[u].text)
        for u in used
        if u in index.by_uid
    }
    rows = []

    for uid, routes in _routes(index, a, playful).items():
        b = index.by_uid[uid]
        text = line_key(b.movie_name, b.text)

        if uid in used or b.movie_name == a.movie_name or not text or text in seen:
            continue

        signals = sorted(routes.values(), reverse=True)
        score = signals[0][0] + 0.6 * (len(signals) - 1)
        reasons = [reason for _, reason in signals]

        if source_uid in index.vectors and uid in index.vectors:
            sim = float(index.vectors[source_uid] @ index.vectors[uid])
            score += 1.6 * max(0.0, sim)
            reasons.append(f"相似度 {sim:.2f}")

        if b.tag.completeness != "完整":
            score -= 3 if b.tag.completeness == "截断" else 1
            reasons.append(b.tag.completeness)

        if b.tag.review_reasons:
            score -= 2
            reasons.extend(b.tag.review_reasons)

        if a.tag.question_mode == b.tag.question_mode == "真实询问":
            score -= 2
            reasons.append("连续提问")

        if score >= 3:
            rows.append(Candidate(b, round(score, 3), tuple(reasons)))

    rows.sort(key=lambda item: (-item.score, item.line.uid))

    counts = Counter()
    result = []

    for item in rows:
        movie = item.line.movie_name
        text = line_key(movie, item.line.text)

        if text in seen or counts[movie] >= max_per_movie:
            continue

        seen.add(text)
        counts[movie] += 1
        result.append(item)

        if len(result) == top_k:
            break

    return result


def load_annotated_lines(
    config: AnnotationConfig,
    cache_db=DB_PATH,
) -> list[DialogueLine]:
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"
    sql = """
        SELECT
            line_uid AS uid,
            movie_name,
            text,
            start_sec,
            end_sec,
            CASE WHEN gap_before_sec BETWEEN 0 AND 3
                 THEN LAG(text) OVER w
            END AS prev,
            CASE WHEN gap_after_sec BETWEEN 0 AND 3
                 THEN LEAD(text) OVER w
            END AS next
        FROM movie_lines
        WINDOW w AS (
            PARTITION BY movie_name
            ORDER BY start_sec, line_uid
        )
        ORDER BY movie_name, start_sec, line_uid
    """

    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(sql).fetchall()

    inputs = [
        DialogueInput(
            uid=r["uid"],
            text=r["text"],
            prev=r["prev"],
            next=r["next"],
        )
        for r in rows
    ]

    cache_uri = cache_db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(cache_uri, uri=True)) as db:
        tags = load_cache(db, inputs, config).cached

    return [
        DialogueLine(
            r["movie_name"],
            r["text"],
            r["start_sec"],
            r["end_sec"],
            tags[r["uid"]],
        )
        for r in rows
        if r["uid"] in tags and r["end_sec"] > r["start_sec"]
    ]
