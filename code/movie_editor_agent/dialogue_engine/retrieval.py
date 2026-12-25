## 	召回可以衔接的下一句台词

"""跨电影对白的素材读取与召回索引。"""

import csv
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np

from ..config import DATA_DIR
from .schema import DialogueAnnotation, DialogueInput
from .storage import DB_PATH, AnnotationConfig, load_cache

INDEX_DIR = DATA_DIR / "index"

KeywordKind = Literal["原词", "提炼"]

_TRANSLATE = str.maketrans(
    "脫嗎這個來誰說麼為給寫樣沒開關針過錯對會讓還頭們麽裡國車錢機門電話愛學時見",
    "脱吗这个来谁说么为给写样没开关针过错对会让还头们么里国车钱机门电话爱学时见",
)


@lru_cache(maxsize=32768)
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
    parts: tuple["DialogueLine", ...] = ()

    @property
    def uid(self) -> str:
        return self.tag.uid

    @property
    def last_uid(self) -> str:
        return self.parts[-1].uid if self.parts else self.uid

    @property
    def label(self) -> str:
        return f"{self.uid}..{self.last_uid}" if self.parts else self.uid

    @cached_property
    def keys(self):
        return frozenset(k for part in (self, *self.parts)
                         if (k := line_key(part.movie_name, part.text)))

    def item(self) -> dict[str, str]:
        data = {"line_uid": self.uid}
        if self.parts:
            data["end_line_uid"] = self.last_uid
        return data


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
    weights: dict[str, float] = field(default_factory=dict)
    patterns: dict[str, set[str]] = field(default_factory=dict)
    short: set[str] = field(default_factory=set)

    @cached_property
    def matrix(self):
        ids = tuple(u for u in self.by_uid if u in self.vectors)
        return ids, np.asarray([self.vectors[u] for u in ids], dtype=np.float32)

    def nearest(self, uid: str):
        if uid not in self.vectors:
            return
        ids, vectors = self.matrix
        if not ids:
            return
        values = np.einsum("ij,j->i", vectors, self.vectors[uid])
        for j in np.argpartition(values, -min(36, len(ids)))[-36:]:
            if values[j] >= .64:
                yield ids[j], float(values[j])


# 指代、语气、泛问句不能单独充当接龙依据。保留“变成”等有动作信息的词。
_GENERIC = set("""
怎么 怎样 这样 这个 那个 这么 那么 那样 什么 为什么 为啥 谁 哪里 哪儿 多少 什么时候
怎么了 怎么办 怎么样 干什么 什么样 成这样 就这样 你怎么 我怎么 是不是 就是 不是 可以
没有 到底 可能 不可能 真的 真的很 知道 不知道 是的 不是的 不要 没有了 这是 还有
我们 你们 他们 人家 自己 我们的 你自己 现在 一下 一个 时候 事情 东西 觉得 以为 看着
不行 好的 没事 好像 应该 不能 不会 你说 我说 所以 因为 然后 如果 今天 刚才 这里 那里
你看 我看 看到 看见 别人 人家 后边 前边 没什么 早就 第一 后来 原来 哪里 关系 找你 找我
没关系 出现 不去 出来 回去 过去 大家 什么事 没有了 对不起 还有人 好了 以后 这件事
给你 给您 给我 给他 给她 想要 让你 让我 你要 我要 他说 那就 我们俩 他俩 你们俩
咱们 说的 说话 那个样子 样子 看你 别说 你觉得 反正 那是 可是 那种 见到
行了 行啊 这么多 那么多 有什么 有什么事 这件 你有 为什么不 没办法 我想 我会 不知道啊
来了 有人 去了 走了 进去 回来 真好 这个人 还有人 没事儿 说什么
没错 不错 明白 不明白 不管 不敢 不成 问题 意思 干嘛 干啥 其实 本来 当然 必须 确实
肯定 完全 绝对 一直 已经 还是 但是 不过 而且 虽然 只要 除非 怎么着 干脆 顺便 收到
来吧 过来 出去 回去 下来 上来 出来 进来 咱俩 你俩 挺好 好吧 行吧 走吧
""".split())
_OBJECTS = set("""
照片 相片 相机 电视 电视机 手机 电话 电脑 机器 飞船 飞机 汽车 自行车 车钥匙 钥匙
广播 录音机 证件 身份证 结婚证 合同 保险 电影票 门票 火车票 电视票
钱包 银行卡 钞票 支票 现金 葡萄 苹果 香蕉 西瓜 土豆 鸡蛋 饺子 面条 饭菜 酒杯 酒瓶
衣服 裤子 鞋子 帽子 眼镜 戒指 钻石 项链 手表 书包 作业 试卷 课本 礼物 蛋糕
房子 房间 门口 窗户 桌子 椅子 床单 盒子 镜子 镜头 棍子 手枪 子弹 炸弹 炸药
月球 月亮 地球 太阳 火箭 石头 大腿 脑袋 脑子 头发 眼睛 鼻子 嘴巴 肚子 耳朵
袋鼠 黑猫 御猫 妖猫 棺材 宝剑 金箍棒 月光宝盒 照妖镜 毒药 解药 宇航服 吉他 钢琴
奖状 户口本 婚纱 红包 遗产 股票 火锅 白酒 啤酒 麻将 砖头 锤子 钳子
妖怪 神仙 皇上 皇帝 娘娘 贵妃 姑妈 老师 校长 院长 主任 经理 老板 警察 医生 诗人 歌手
""".split())
_COMEDY = set("""
故意 杀了 疯了 离婚 结婚 分手 出轨 发财 破产 报警 救命 完蛋 后悔 下毒 暗恋 表白
私奔 穿越 做梦 吓死 气死 打死 弄死 笑死 吹牛 丢人 发疯 神经病 有病 冤枉 报仇 造反
相亲 怀孕 赔钱 欠钱 算命 发誓 投降 认错 闭嘴 滚蛋 打脸 碰瓷 吃软饭 耍流氓 傻子 骗子
""".split())
_OBJECT_RE = re.compile("|".join(sorted(_OBJECTS, key=lambda w: (-len(w), w))))
_COMEDY_RE = re.compile("|".join(sorted(_COMEDY, key=lambda w: (-len(w), w))))
_ACTION = re.compile(r"([修改画剪打弄变摔拍砸搞写唱做吓气伤骂骗吃喝穿烧撞跑笑哭累杀逼救])(?:成|得|坏|掉|死|完)")

_YES_SHORT = re.compile(
    r"^(?:是|对|没错|不错|那是|当然|可不是|就是|确实|必须的?|肯定|也是|好啊|行啊|我承认|猜对了|对啊|是啊|真的)[啊呀嘛的呢吧呗啦]*$"
)
_NO_SHORT = re.compile(
    r"^(?:不是|没有|不对|不可能|才不是|才没有|绝不|绝对没有|哪有|胡说|扯淡|拉倒吧?|休想|做梦|别瞎说|不|没|屁)[啊呀嘛的呢吧呗啦]*$"
)
_PRAISE = re.compile(
    r"(?:好看|漂亮|真美|好美|真帅|好帅|厉害|真棒|优秀|了不起|天才|佩服|真好|有本事|能干|大英雄|完美|善良|聪明|有眼光|太强)"
)
_NEG_PREFIX = re.compile(r"^(?:不|没|别|哪|啥|什么|才不|算不上)")
_ROAST = re.compile(
    r"(?:吹牛|拉倒|得了吧|少来|想得美|做梦|不要脸|恶心|省省吧|就你|就这|真能装|装糊涂|装什么|神经病|脑子|扯淡|瞎|笑死|滚|傻子|蠢|丑|放屁|个屁|追求)"
)
_CAREFREE = re.compile(
    r"^(?:无所谓|随便你?|那又怎么样|那又如何|关我什么事|关我屁事|我不怕|谁怕|怕你|来呀|来吧|来啊|请便|你请便|吓唬谁|你吓唬谁|你可吓死我了|吓死我了|就这|行啊|好啊|谢谢|爱咋咋|我才不怕|切)"
)
_ABSURD = re.compile(
    r"(?:关你屁事|关你什么事|无可奉告|就不告诉你|这是秘密|秘密|我是神仙|神仙|外星人|袋鼠|妖怪|穿越|做梦|鬼压床|鬼踢头|疯了|因为我帅|问你妈|神经病|杀猪|发财|绑架|算命|吹牛)"
)
_ADMIT = re.compile(r"^(?:就是我|是我|我承认|没错就是我|我故意的|我就是故意的)[啊呀呢吧啦干的]*$")


def _patterns(text: str):
    if re.search(r"[^成]成这样[了呢啊吗呀]{0,3}$", text):
        yield "结果句式"
    if re.search("得.{0,5}(狠|厉害|过分|惨|难看|坏)|做了什么|害死|搞砸|弄坏", text):
        yield "结果评价"
    if re.fullmatch(r"(你|你是|是不是)?故意的[吗啊]?", text):
        yield "追问动机"
    for verb in _ACTION.findall(text):
        yield "动作" + verb


def _weight(word: str, count: int, size: int) -> float:
    # 有上限的逆文档频率，避免罕见的转写噪声仅靠稀有度获胜。
    rarity = min(1.4, math.log((size + 1) / (count + 1)) / 5)
    bonus = 1.65 if word in _OBJECTS else (1.35 if word in _COMEDY else 0.0)
    return 6.0 + .35 * min(4, len(word)) + rarity + bonus


def _expand(index: DialogueIndex) -> None:
    chars = defaultdict(set)
    for uid, line in index.by_uid.items():
        text = _plain(line.text)
        if len(text) <= 5 and line.tag.question_mode == "非问句":
            index.short.add(uid)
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
        for uid in tuple(hits):
            if word == "天上" and re.search("天上[班学课车]", _plain(index.by_uid[uid].text)):
                del hits[uid]
        for uid in hits:
            index.words.setdefault(uid, set()).add(word)
        index.weights[word] = _weight(word, len(hits), len(index.by_uid))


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
        plain = _plain(line.text)
        for name in _patterns(plain):
            index.patterns.setdefault(name, set()).add(uid)
        if line.tag.completeness == "完整" and not line.tag.review_reasons:
            if len(plain) <= 12 and _CAREFREE.search(plain):
                index.patterns.setdefault("不在乎", set()).add(uid)
            if len(plain) <= 14 and (set(line.tag.acts) & {"调侃", "挑衅", "反击", "质疑"}) and _ROAST.search(plain):
                index.patterns.setdefault("嘲讽", set()).add(uid)
            if line.tag.question_mode == "非问句" and 3 <= len(plain) <= 14 and _ABSURD.search(plain):
                index.patterns.setdefault("荒诞回答", set()).add(uid)
            if _ADMIT.fullmatch(plain):
                index.patterns.setdefault("直接承认", set()).add(uid)
        for word in (*line.tag.keywords, *_OBJECT_RE.findall(plain), *_COMEDY_RE.findall(plain)):
            word = word.translate(_TRANSLATE)
            if len(word) < 2 or word in _GENERIC or re.fullmatch(r"[我你他她这那就要有不也都的了吗啊呢呀是]+", word):
                continue
            kind = keyword_kind(line.text, word)
            if kind is not None:
                index.by_keyword.setdefault(word, {})[uid] = kind
    _expand(index)
    if use_vectors:
        _load_vectors(index)
        merge_vectors(index, index.vectors)
    return index


def merge_vectors(index: DialogueIndex, vectors: dict):
    index.vectors = dict(vectors)
    for line in index.by_uid.values():
        if line.parts:
            parts = [vectors[p.uid] for p in line.parts if p.uid in vectors]
            if parts:
                v = np.mean(parts, axis=0)
                index.vectors[line.uid] = v / max(1e-8, np.linalg.norm(v))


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
    if topic == "原因":
        if not re.search(r"为什么|为啥|凭什么|怎么会|怎么能|怎么就|何必|何苦|原因|干吗", q):
            return 0
        if not re.search(r"^(?:[我你他她这那也还都就可]*)(?:是?因为|为了|要不是|还不是|谁让|都怪|怪你|所以才)", text):
            return 0
        if len(q) > 5 and not any(q[i:i+2] in text for i in range(len(q)-1)):
            return 0
        return 6.8
    if topic == "去向" and not re.search(r"哪|何处|去什么地方", q):
        return 0
    if topic == "来意":
        if not re.search(r"来干|来做|干什么|干吗|干嘛|什么事|找我|来意|干啥|有何", q):
            return 0
        if re.search(r"^(?:我(?:们)?(?:想|要|来|到|打算|专门)|是?想跟你|来是为了|为了|找你)", text):
            return 10
    if topic == "身份":
        if not re.search(r"是谁[啊呀呢嘛吗你]*$|^[你您他她]?谁[啊呀呢]*$|哪位|什么人|名字|何人|身份|叫什么|何方神圣", q):
            return 0
        if relative := re.search(r"[我你他她](爸|妈|爹|娘|儿子|女儿|媳妇|老婆|老公)", q):
            if not re.search(relative[1] + "(?:妈|爸)?(?:就?是|叫|姓|名)", text):
                return 0
        elif q.startswith(("他", "她")):
            if not text.startswith(q[0]) or not re.search("是|叫|姓|名字", text):
                return 0
        elif not re.match(r"^(?:[哦啊嗯嗨]?(?:我|本人|小的|在下|俺|老子|咱|人家)(?:就?是|叫|姓|名)|是我[啊呀啦]?$)", text):
            return 0
        elif re.fullmatch(r"(?:你|您|你们|您二位)?(?:到底|究竟)?(?:是)?(?:谁|什么人|哪位|何方神圣)[呢啊呀你]*", q):
            return 10.5 if 3 <= len(text) <= 10 else 9
    if topic == "找谁" and not re.search("找谁|找哪|见谁|找什么人", q):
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
        for uid, kind in hits.items():
            points = index.weights[word]
            if "提炼" in (hits[a.uid], kind):
                points -= 0.5
            add(uid, "接龙", points, f"接龙「{word}」{hits[a.uid]}→{kind}")

    q = _plain(a.text)
    for name in _patterns(q):
        if name == "结果句式":
            for uid in index.patterns.get(name, ()):
                add(uid, "句式", 9.0, "句式呼应·动作结果")
        if name.startswith("动作"):
            for uid in index.patterns.get(name, ()):
                add(uid, "句式", 9.7, f"动作呼应「{name[-1]}」")
        if name == "结果评价":
            for uid in index.patterns.get("追问动机", ()):
                add(uid, "回应", 10.0, "结果评价→追问动机")
    nearby = dict(index.nearest(a.uid))
    for uid, sim in nearby.items():
        if uid not in pool and len(q) >= 3:
            add(uid, "语义", 4.5 + 5 * (sim - .64), "语义近邻")
    if playful and re.fullmatch(r"我(?:真|真的)?(?:不是|没有|没).{2,7}", q):
        stem = re.sub(r"^我(?:真|真的)?(?:不是|没有|没)", "", q)
        positives = {"我" + stem, "我就是" + stem}
        for uid in tuple(pool):
            if _plain(index.by_uid[uid].text) in positives:
                add(uid, "反转", 12, "否认→承认")
        for uid in index.patterns.get("直接承认", ()):
            if _plain(index.by_uid[uid].text) in positives or len(stem) >= 3:
                score = 12 if _plain(index.by_uid[uid].text) in positives else 9.4
                add(uid, "反转", score, "否认→承认")
    if playful and "威胁" in a.tag.acts:
        for uid in index.patterns.get("不在乎", ()):
            add(uid, "反转", 9.2, "威胁→不在乎")
    if (
        playful
        and a.tag.question_mode == "非问句"
        and (set(a.tag.acts) & {"评价", "认同", "陈述"})
        and _PRAISE.search(q)
        and not _NEG_PREFIX.search(q)
    ):
        for uid in index.patterns.get("嘲讽", ()):
            add(uid, "反转", 9.0, "夸奖→嘲讽")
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
        if playful and len(q) >= 4:
            for uid in index.patterns.get("荒诞回答", ()):
                if uid in nearby or index.words.get(a.uid, set()) & index.words.get(uid, set()) or len(index.by_uid) <= 500:
                    add(uid, "反转", 8.6, "正经提问→荒诞回答")
            # 大库中优先按向量/高频挑少量强反差荒诞回答，避免稀释正常问答
            if len(index.by_uid) > 500:
                absurd_pool = index.patterns.get("荒诞回答", set())
                ranked_absurd = sorted(
                    (
                        (float(index.vectors[a.uid] @ index.vectors[u]) if (a.uid in index.vectors and u in index.vectors) else 0.0, u)
                        for u in absurd_pool
                        if index.by_uid[u].movie_name != a.movie_name
                    ),
                    reverse=True,
                )[:6]
                for sim_v, uid in ranked_absurd:
                    if sim_v >= 0.42 or a.uid not in index.vectors:
                        add(uid, "反转", 8.6, "正经提问→荒诞回答")

    focused = index.short | pool.keys() | nearby.keys() if len(index.by_uid) > 500 else None
    for act in a.tag.acts:
        for pos, reply in enumerate(_REPLIES.get(act, ())):
            replies = index.by_act.get(reply, set())
            for uid in replies if focused is None else replies & focused:
                add(uid, "回应", 5.5 - 0.35 * pos, f"{act}→{reply}")

    if playful and "命令" in a.tag.acts:
        opposites = (
            (("站住", "别动", "不许动", "别走", "别跑"), ("快走", "快跑", "赶紧走", "滚开")),
            (("闭嘴", "别说", "住口", "别说话"), ("说", "大声", "继续说")),
            (("过来", "进来"), ("滚", "走开", "出去", "别过来")),
            (("坐下", "跪下", "蹲下"), ("起来", "站起来")),
        )
        target_starts: tuple[str, ...] = ()
        for left_cmds, right_cmds in opposites:
            if q.startswith(left_cmds):
                target_starts = right_cmds
                break
            if q.startswith(right_cmds):
                target_starts = left_cmds
                break
        if target_starts:
            for uid in index.by_act.get("命令", ()):
                if _plain(index.by_uid[uid].text).startswith(target_starts):
                    add(uid, "反转", 8.4, "反向命令")

    if yes_no or rhetorical:
        for act, pat in (("认同", _YES_SHORT), ("否认", _NO_SHORT)):
            for uid in index.by_act.get(act, ()):
                plain_b = _plain(index.by_uid[uid].text)
                size = len(plain_b)
                if size <= 5 and pat.fullmatch(plain_b):
                    twist = playful and rhetorical and act == "认同"
                    if twist and not _YES_SHORT.fullmatch(plain_b):
                        twist = False
                    points = (9 if twist else 6.5) + (0.4 if size <= 2 else 0)
                    add(
                        uid,
                        "反转" if twist else "回应",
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
    seen = {k for u in used if u in index.by_uid for k in index.by_uid[u].keys}
    source_text = _plain(a.text)
    rows = []

    for uid, routes in _routes(index, a, playful).items():
        b = index.by_uid[uid]
        text = line_key(b.movie_name, b.text)

        if uid in used or b.movie_name == a.movie_name or not text or seen & b.keys:
            continue

        signals = sorted(routes.values(), reverse=True)
        score = signals[0][0] + 0.6 * (len(signals) - 1)
        reasons = [reason for _, reason in signals]

        if source_uid in index.vectors and uid in index.vectors:
            sim = float(index.vectors[source_uid] @ index.vectors[uid])
            score += 1.6 * max(0.0, sim)
            if "接龙" not in routes and routes.keys() <= {"回应", "语义"} and sim < .48:
                score -= 1.5
            reasons.append(f"相似度 {sim:.2f}")
        if source_text == text[1]:
            score -= 4
            reasons.append("原句复读")
        if len(text[1]) <= 1:
            score -= 2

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

        if item.line.keys & seen or counts[movie] >= max_per_movie:
            continue

        seen.update(item.line.keys)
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
