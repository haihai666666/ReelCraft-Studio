## 寻找两段对白之间的桥接台词


"""在两段固定对白之间寻找可插入的原片台词。"""

import re
from collections import Counter
from dataclasses import dataclass
from functools import cache

from .retrieval import (
    Candidate,
    DialogueIndex,
    DialogueLine,
    _plain,
    line_key,
    build_index,
    recall_next,
)


@dataclass(frozen=True)
class Bridge:
    start: DialogueLine
    steps: tuple[Candidate, ...]
    score: float

    @property
    def middle(self) -> tuple[DialogueLine, ...]:
        return tuple(c.line for c in self.steps[:-1])

    @property
    def lines(self) -> tuple[DialogueLine, ...]:
        return (self.start,) + tuple(c.line for c in self.steps)


def _key(line: DialogueLine) -> tuple[str, str] | None:
    return line_key(line.movie_name, line.text)


def _follow_up(
    a: DialogueLine,
    b: DialogueLine,
) -> Candidate | None:
    if a.tag.question_mode != "非问句":
        return None

    t, q = _plain(a.text), _plain(b.text)
    asks = b.tag.asks

    if "身份" in asks and q.startswith("她") and re.search("女人|女孩|姑娘|女生", t):
        return Candidate(b, 8.0, ("追问·女性身份",))

    if "身份" in asks and q.startswith("他") and re.search("男人|男孩|小伙", t):
        return Candidate(b, 8.0, ("追问·男性身份",))

    if "来意" in asks and "身份" in a.tag.answers and t.startswith(("我是", "我叫")):
        return Candidate(b, 7.0, ("自我介绍→追问来意",))

    moving = re.search("站住|别跑|别走|快走|赶紧走", t)

    if "去向" in asks and "哪" in q and "命令" in a.tag.acts and moving:
        return Candidate(b, 7.5, ("移动指令→追问去向",))

    if re.fullmatch(r"(为什么|为啥)[呀啊呢]?", q) and "去向" in a.tag.answers:
        return Candidate(b, 7.5, ("去向→追问原因",))

    return None


def _score(steps: tuple[Candidate, ...]) -> float:
    scores = [c.score for c in steps]
    mean = sum(scores) / len(scores)
    cuts = sum(c.line.tag.completeness == "截断" for c in steps[:-1])
    return 0.6 * mean + 0.4 * min(scores) - 0.45 * (len(scores) - 1) - cuts


def _order(steps: tuple[Candidate, ...]):
    return (-_score(steps), tuple(c.line.uid for c in steps))


def find_bridges(
    index: DialogueIndex,
    start_uid: str,
    end_uid: str,
    *,
    min_middle: int = 1,
    max_middle: int = 3,
    top_k: int = 3,
    beam_width: int = 24,
    used_uids: set[str] | None = None,
    playful: bool = True,
) -> list[Bridge]:
    if not 0 <= min_middle <= max_middle:
        raise ValueError("中间句数范围不合法")
    if top_k < 1 or beam_width < 1:
        raise ValueError("top_k 和 beam_width 必须为正")

    bank = index.by_uid
    start, end = bank[start_uid], bank[end_uid]
    blocked = set(used_uids or ()) - {start_uid, end_uid}
    text = {u: _key(line) for u, line in bank.items()}
    banned = {text[u] for u in blocked if u in bank}

    if not text[start_uid] or not text[end_uid] or text[start_uid] == text[end_uid]:
        return []

    if text[start_uid] in banned or text[end_uid] in banned:
        return []

    questions = {
        b.uid: b
        for b in bank.values()
        if b.tag.question_mode == "真实询问"
        and b.tag.completeness == "完整"
        and not b.tag.review_reasons
    }

    @cache
    def finish(uid: str) -> Candidate | None:
        a = bank[uid]
        if a.movie_name == end.movie_name:
            return None

        pair = build_index([a, end], use_vectors=False)
        pair.vectors = index.vectors

        shared = index.words.get(uid, set()) & index.words.get(end_uid, set())

        for w in shared:
            pair.words.setdefault(uid, set()).add(w)
            pair.by_keyword[w] = {u: index.by_keyword[w][u] for u in (uid, end_uid)}

        hits = recall_next(pair, uid, playful=playful)

        if end_uid in questions:
            extra = _follow_up(a, end)
            if extra:
                hits.append(extra)

        return max(hits, key=lambda c: c.score, default=None)

    @cache
    def outgoing(uid: str):
        a = bank[uid]

        rows = recall_next(
            index,
            uid,
            top_k=beam_width,
            max_per_movie=beam_width,
            used_uids=blocked | {start_uid, end_uid},
            playful=playful,
        )

        choices = {c.line.uid: c for c in rows}

        for b in questions.values():
            if b.movie_name == a.movie_name or text[b.uid] in banned:
                continue

            extra = _follow_up(a, b)
            old = choices.get(b.uid)

            if extra and (old is None or extra.score > old.score):
                choices[b.uid] = extra

        return tuple(choices.values())

    frontier = [()]
    finished = []

    if min_middle == 0:
        direct = finish(start_uid)
        if direct:
            finished.append((direct,))

    for depth in range(1, max_middle + 1):
        expanded = []

        for path in frontier:
            uid = path[-1].line.uid if path else start_uid

            seen = {text[start_uid], text[end_uid]}
            seen.update(text[c.line.uid] for c in path)

            for c in outgoing(uid):
                key = text[c.line.uid]

                if not key or key in banned or key in seen:
                    continue

                new_path = path + (c,)

                if depth >= min_middle:
                    last = finish(c.line.uid)
                    if last:
                        finished.append(new_path + (last,))

                if depth < max_middle:
                    expanded.append(new_path)
        if not expanded:
            break

        frontier = []
        tails = Counter()

        for path in sorted(expanded, key=_order):
            tail = path[-1].line.uid

            if tails[tail] >= 2:
                continue

            tails[tail] += 1
            frontier.append(path)

            if len(frontier) >= beam_width:
                break

    result = []
    unique = set()

    for path in sorted(finished, key=_order):
        signature = tuple(text[c.line.uid] for c in path[:-1])

        if signature in unique:
            continue

        unique.add(signature)

        result.append(
            Bridge(
                start,
                path,
                round(_score(path), 3),
            )
        )

        if len(result) == top_k:
            break

    return result
