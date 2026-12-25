"""在读取标注后检查分句。所有合并均为内存视图，不改索引、标注或原始时间。"""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from .retrieval import INDEX_DIR, DialogueLine, _plain, keyword_kind, needs_timing_check
from .timing import MAX_DIALOGUE_CLIP_SEC

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    lazy_pinyin = None
    Style = None

_OPEN = re.compile(
    r"(?:证据说|理由说|凭什么说|的意思是|的原因是|告诉你们?说|我想问一下|记不记得|"
    r"之所以|只要|要不然的话|既然|如果说|无论是|能不能把|[要想能得]把|"
    r"因为|为了|除了|关于|难道是|究竟是|到底是|是因为|我打算|的出现|"
    r"我想要|我觉得|我认为|我希望|我想说|就是为了|我想知道|我只是想|我说的是|"
    r"未来的|可是|但是|然而|而且|并且|虽然|尽管|否则|不然|因此|于是|比如|譬如|"
    r"(?:变成|成为|这是|就是|还有|只有|像)一[条位只颗张份种件])$"
)
_DANGLING_SOLO = re.compile(r"^(?:结果|然后|接着|所以|可是|但是|不过|其实|而且|或者|像)$")
_PARTICLE = re.compile(r"^(?:的|了|呢|吗|吧|的呢|的吗|的呀)$")
_ENDS = re.compile(r"[。？！!?…][”’」]?$")
_HANGING = re.compile(r"[，,、：:]$|[，,](?:怎么|这样|这个|然后|所以|但是|为什么)[。.]?$")


@dataclass
class Units:
    lines: dict[str, DialogueLine]
    owner: dict[str, str]
    blocked: dict[str, str]

    def check(self, uids: list[str]) -> str:
        for uid in uids:
            if uid in self.blocked:
                return self.blocked[uid]
            head = self.owner.get(uid)
            if head and not {p.uid for p in self.lines[head].parts}.issubset(uids):
                return f"台词只取了半句，请使用完整范围 {self.lines[head].label}"
        return ""


def _joins(left, right, tag) -> bool:
    if not right or left["movie_name"] != right["movie_name"]:
        return False
    if int(right["line_uid"].rsplit(":", 1)[1]) != int(left["line_uid"].rsplit(":", 1)[1]) + 1:
        return False
    s = left["text"].strip()
    if _ENDS.search(s):
        return False
    a, b = _plain(s), _plain(right["text"])
    gap = right["start_sec"] - left["end_sec"]
    if not a or not b or gap < -.10:
        return False
    known = {x["speaker"] for x in (left, right)} - {"未知", "", None}
    if len(known) > 1:
        return False
    # 孤立助词的索引可能落在停顿末尾，最终边界必须由整段原音复核。
    broken = tag is not None and tag.completeness == "截断"
    if _PARTICLE.fullmatch(b):
        return len(a) >= 3 and gap <= (1.5 if broken else .20)
    if gap > .48:
        return False
    if _OPEN.search(a) or _DANGLING_SOLO.fullmatch(a) or s.endswith(("，", ",", "、", "：", ":")):
        return True
    if re.search(r"(?:[他她我你]自己|[我你他她]这[一位个名]?[\u4e00-\u9fff]{1,5})$", a):
        return bool(re.match(r"^(?:是|要|就|才|给|把|被|也|都|能|想|让|还|怎么|为什么)", b))
    if re.match(r"^(?:之所以|既然|只要|如果|要是)", a):
        return bool(re.match(r"^(?:那|[我你他她]?[也就才]|是因为|是为了)", b))
    return broken and gap <= .18 and left["speaker"] == right["speaker"] and bool(known)


def _edge_problem(row) -> str:
    text, raw = _plain(row["text"]), _plain(row["raw_asr_text"] or "")
    if not raw or raw == text:
        return ""
    # 检查任一方向的前后缀实词缺失（TXT 正字截断或原 ASR 漏字都会导致切点对齐失败）
    shorter, longer = (raw, text) if len(raw) < len(text) else (text, raw)
    if len(shorter) < len(longer) and (longer.startswith(shorter) or longer.endswith(shorter)):
        extra = longer[len(shorter):] if longer.startswith(shorter) else longer[:-len(shorter)]
        if not re.fullmatch("[呀啊呢啦哦哎吗吧]", extra):
            return "原始识别与修正文本首尾实词不一致，换用其他台词"
    # 允许同音正字（如 马东眉->马冬梅），仅拦截读音实质偏差较大的错配行
    if lazy_pinyin is not None and min(len(text), len(raw)) >= 3:
        py_t = lazy_pinyin(text, style=Style.NORMAL)
        py_r = lazy_pinyin(raw, style=Style.NORMAL)
        if py_t != py_r:
            sim = SequenceMatcher(None, py_t, py_r, autojunk=False).ratio()
            if sim < 0.62:
                return "原始识别与修正文本存在关键内容差异，换用其他台词"
    return ""


def _merge(parts: tuple[DialogueLine, ...]) -> DialogueLine:
    head, tail = parts[0], parts[-1]
    text = "".join(p.text.strip() for p in parts)
    # 只从这个完整片段中提取，不能借用前后其他对白里的关键词。
    keys = dict.fromkeys(w for p in parts for w in p.tag.keywords if keyword_kind(text, w))
    question = next((p.tag for p in parts if p.tag.question_mode != "非问句"), head.tag)
    tag = head.tag.model_copy(update={
        "keywords": list(keys)[:3], "completeness": "完整",
        "question_mode": question.question_mode, "asks": question.asks,
        "acts": question.acts, "answers": [] if question.asks else head.tag.answers,
        "review_reasons": [],
    })
    return replace(head, text=text, end_sec=tail.end_sec, tag=tag, parts=parts)


def resolve_span(bank, units: Units, uid: str, end: str = "") -> DialogueLine:
    """工具传入首 UID 时自动取整句。显式范围必须覆盖所有从属分句。"""
    if uid not in bank:
        raise ValueError(f"当前标注库没有 {uid}")
    if uid in units.blocked:
        raise ValueError(f"{uid} {units.blocked[uid]}")
    if uid in units.owner and units.owner[uid] != uid:
        raise ValueError(f"{uid} 不能单独使用，请选 {units.lines[units.owner[uid]].label}")
    auto = units.lines[uid]
    if not end or end == auto.last_uid:
        return auto
    movie, start = uid.rsplit(":", 1)
    if end not in bank or bank[end].movie_name != movie:
        raise ValueError(f"{uid} 的结束行不在同一影片或缺少标注")
    lo, hi = int(start), int(end.rsplit(":", 1)[1])
    if not 0 < hi - lo <= 3:
        raise ValueError(f"{uid} 的合并区间必须为同片连续 2 到 4 行")
    span = [f"{movie}:{i:04d}" for i in range(lo, hi + 1)]
    if problem := units.check(span):
        raise ValueError(problem)
    if not all(u in bank for u in span):
        raise ValueError(f"{uid} 的合并区间缺少标注")
    parts = tuple(bank[u] for u in span)
    if units.owner.get(end) is None and parts[-1].tag.completeness == "截断":
        raise ValueError(f"合并至 {end} 仍为半句")
    return _merge(parts)


def review_units(bank: dict[str, DialogueLine]) -> Units:
    out = Units({}, {}, {})
    if not bank:
        return out
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT line_uid,movie_name,text,speaker,raw_asr_text,start_sec,end_sec "
            "FROM movie_lines ORDER BY movie_name,line_uid"
        ).fetchall()

    i = 0
    while i < len(rows):
        start = i
        while i + 1 < len(rows):
            line = bank.get(rows[i]["line_uid"])
            if not _joins(rows[i], rows[i + 1], line.tag if line else None):
                break
            i += 1
        group = rows[start:i + 1]
        i += 1
        ids = [r["line_uid"] for r in group]
        if not any(uid in bank for uid in ids):
            continue
        last = group[-1]["text"].strip()
        problem = next((why for r in group if (why := _edge_problem(r))), "")
        if len(ids) > 4 or any(u not in bank for u in ids):
            problem = "连续分句超出合并范围或缺少可用标注"
        elif _OPEN.search(_plain(last)) or _DANGLING_SOLO.fullmatch(_plain(last)) or _HANGING.search(last):
            problem = "句尾仍在引出下文"
        elif len(ids) == 1:
            tag = bank[ids[0]].tag
            unresolved = (tag.question_mode == "真实询问" and not _ENDS.search(last)
                          and re.search(r"(?:把|被|给|让).+(?:这样|那样|这个|那个|这种|那种)$", _plain(last))
                          and i < len(rows) and rows[i]["movie_name"] == group[-1]["movie_name"]
                          and abs(rows[i]["start_sec"] - group[-1]["end_sec"]) < .15)
            if _PARTICLE.fullmatch(_plain(last)) or unresolved:
                problem = "孤立助词或缺少后半句的疑问句"
        else:
            parts = tuple(bank[u] for u in ids)
            if (parts[-1].end_sec - parts[0].start_sec > MAX_DIALOGUE_CLIP_SEC
                    or len({r["speaker"] for r in group} - {None, "", "未知"}) > 1
                    or any(p.tag.review_reasons and not _PARTICLE.fullmatch(_plain(p.text))
                           for p in parts)
                    or any(needs_timing_check(p.text, round(p.end_sec - p.start_sec, 2)) for p in parts)
                    or (parts[-1].tag.completeness == "截断" and not _PARTICLE.fullmatch(_plain(last)))
                    or len({p.keys for p in parts}) < len(parts)):
                problem = "合并后仍有歧义、重复、截断或时长异常"
        if problem:
            out.blocked.update({u: problem for u in ids})
        elif len(ids) == 1:
            out.lines[ids[0]] = bank[ids[0]]
        else:
            out.lines[ids[0]] = _merge(parts)
            out.owner.update({u: ids[0] for u in ids})
    return out
