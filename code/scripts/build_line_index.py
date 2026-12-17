"""多电影离线全片 Whisper 精转 + TXT 角色对齐与安全正字纠错 + bge-m3 语义建库脚本。"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
from openai import OpenAI

try:
    from pypinyin import Style, lazy_pinyin

    HAS_PYPINYIN = True
except ImportError:
    HAS_PYPINYIN = False

from movie_editor_agent.config import DATA_DIR, discover_movies, load_env
from movie_editor_agent.tools.asr_tools import (
    _get_whisper_model,
    _split_into_fine_sentences,
)
from movie_editor_agent.tools.transcript_tools import DialogueLine, parse_transcript

INDEX_DIR = DATA_DIR / "index"
DB_PATH = INDEX_DIR / "movie_lines.sqlite"
EMB_PATH = INDEX_DIR / "embeddings.npz"

ZH_ALNUM_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")
ZH_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")
CLAUSE_SPLIT_RE = re.compile(r"[。？！?!；;]+")


@dataclass(frozen=True)
class TxtClause:
    start_sec: int
    speaker: str
    text: str
    clean: str
    pinyin: str


def clean_alnum(text: str) -> str:
    return ZH_ALNUM_RE.sub("", text)


def to_pinyin_str(clean_text: str) -> str:
    if not HAS_PYPINYIN or not clean_text:
        return ""
    return " ".join(lazy_pinyin(clean_text, style=Style.NORMAL))


def expand_txt_clauses(txt_lines: list[DialogueLine]) -> list[TxtClause]:
    """把原 TXT 中的长行按句末标点拆成短子句，防止长段覆盖短时间 Whisper 切片。"""
    clauses: list[TxtClause] = []
    for d in txt_lines:
        parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(d.text) if p.strip()]
        # 同时保留短句本身，便于整句精确匹配
        candidates = parts if len(parts) > 1 else [d.text.strip()]
        for c in candidates:
            c_clean = clean_alnum(c)
            if len(c_clean) < 2:
                continue
            clauses.append(
                TxtClause(
                    start_sec=d.start_sec,
                    speaker=d.speaker,
                    text=c,
                    clean=c_clean,
                    pinyin=to_pinyin_str(c_clean),
                )
            )
    return clauses


def build_homophone_name_map(top_speakers: list[str]) -> dict[tuple[str, ...], str]:
    """仅为 3~4 字纯中文角色名建立同音映射（防 2 字常用词如'张扬/下落'被误替换）。"""
    if not HAS_PYPINYIN:
        return {}
    mapping: dict[tuple[str, ...], str] = {}
    for name in top_speakers:
        if 3 <= len(name) <= 4 and ZH_ONLY_RE.match(name):
            py_key = tuple(lazy_pinyin(name, style=Style.NORMAL))
            mapping.setdefault(py_key, name)
    return mapping


def fix_homophone_names(text: str, name_map: dict[tuple[str, ...], str]) -> str:
    """对 TXT 漏录句中出现的同音错别角色名做安全兜底替换（如 马东梅 -> 马冬梅）。"""
    if not HAS_PYPINYIN or not name_map or len(text) < 3:
        return text

    chars = list(text)
    n = len(chars)
    i = 0
    while i < n:
        replaced = False
        for length in (4, 3):
            if i + length <= n:
                seg = "".join(chars[i : i + length])
                if ZH_ONLY_RE.match(seg):
                    py_key = tuple(lazy_pinyin(seg, style=Style.NORMAL))
                    target = name_map.get(py_key)
                    if target and target != seg:
                        chars[i : i + length] = list(target)
                        i += length
                        replaced = True
                        break
        if not replaced:
            i += 1
    return "".join(chars)


def align_speaker_and_proofread(
    u_start: float,
    raw_text: str,
    clauses: list[TxtClause],
    name_map: dict[tuple[str, ...], str],
) -> tuple[str, str, bool]:
    """
    从原 TXT 子句中：
    1) 匹配并贴回说话人 speaker；
    2) 仅在满足【近等长 + 高字面/拼音相似度】时用 TXT 正字校对文本；
    3) 未命中 TXT 子句时，对 3~4 字角色名做同音兜底替换。
    返回: (speaker, final_text, is_corrected)
    """
    u_clean = clean_alnum(raw_text)
    if len(u_clean) < 2:
        return "未知", raw_text, False

    u_py = to_pinyin_str(u_clean)
    best_speaker_score, best_speaker = 0.0, "未知"
    best_fix_score, best_fix_text = 0.0, ""

    for c in clauses:
        if c.start_sec < u_start - 90 or c.start_sec > u_start + 20:
            continue

        # 1. 计算字面相似度与拼音相似度
        char_sim = (
            0.85
            if u_clean in c.clean
            else SequenceMatcher(None, u_clean, c.clean).ratio()
        )
        py_sim = (
            SequenceMatcher(None, u_py, c.pinyin).ratio()
            if (HAS_PYPINYIN and u_py and c.pinyin)
            else 0.0
        )
        combined = max(char_sim, py_sim)

        # 贴回说话人（放宽要求，包含子串即可）
        if c.speaker != "未知" and combined > best_speaker_score:
            best_speaker_score, best_speaker = combined, c.speaker

        # 2. 严格文本纠错安全锁：必须近等长（差<=2字）且高相似
        if abs(len(u_clean) - len(c.clean)) <= 2:
            if (char_sim >= 0.65 or py_sim >= 0.85) and combined > best_fix_score:
                best_fix_score, best_fix_text = combined, c.text

    speaker = best_speaker if best_speaker_score >= 0.45 else "未知"

    if best_fix_text:
        final_text = best_fix_text
    else:
        final_text = fix_homophone_names(raw_text, name_map)

    is_corrected = clean_alnum(final_text) != u_clean
    return speaker, final_text, is_corrected


def init_db() -> sqlite3.Connection:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS indexed_movies (
            movie_name TEXT PRIMARY KEY,
            video_mtime REAL NOT NULL,
            line_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS movie_lines (
            line_uid TEXT PRIMARY KEY,
            movie_name TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            duration_sec REAL NOT NULL,
            gap_before_sec REAL,
            gap_after_sec REAL,
            speaker TEXT DEFAULT '未知',
            text TEXT NOT NULL,
            raw_asr_text TEXT NOT NULL,
            char_count INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_lines_movie ON movie_lines(movie_name);
        CREATE INDEX IF NOT EXISTS idx_lines_dur ON movie_lines(duration_sec);
        """
    )
    conn.commit()
    return conn


def index_single_movie(
    conn: sqlite3.Connection,
    movie_name: str,
    video_path: Path,
    txt_path: Path | None,
    force: bool = False,
):
    mtime = video_path.stat().st_mtime
    row = conn.execute(
        "SELECT video_mtime, line_count FROM indexed_movies WHERE movie_name = ?",
        (movie_name,),
    ).fetchone()
    if not force and row and abs(row[0] - mtime) < 1.0:
        print(f"⏭️  跳过已入库电影：《{movie_name}》（{row[1]} 句）")
        return

    txt_lines = parse_transcript(txt_path) if (txt_path and txt_path.exists()) else []
    clauses = expand_txt_clauses(txt_lines)
    top_speakers = [
        name
        for name, _ in Counter(
            d.speaker for d in txt_lines if d.speaker != "未知"
        ).most_common(15)
    ]
    name_map = build_homophone_name_map(top_speakers)

    prompt = f"以下是电影《{movie_name}》的普通话对白，请使用标准简体中文和常用标点。"
    if top_speakers:
        prompt += f" 常见人物名：{'、'.join(top_speakers)}。"

    print(
        f"\n🎬 开始全片精转：《{movie_name}》（pypinyin={'已启用' if HAS_PYPINYIN else '未安装'}）..."
    )
    t0 = time.perf_counter()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
            capture_output=True,
        )
        print(f"   🔊 音频抽取完成（{time.perf_counter() - t0:.1f}s），启动 Whisper...")

        model, device_label = _get_whisper_model()
        segments_gen, info = model.transcribe(
            str(wav_path),
            language="zh",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250},
            word_timestamps=True,
            initial_prompt=prompt,
        )
        total_dur = getattr(info, "duration", 0.0) or 0.0
        total_min = total_dur / 60.0
        print(
            f"   ⚡ 模型已就绪：{device_label} | 全片时长 {total_min:.1f} 分钟，开始逐段转写...",
            flush=True,
        )

        t_asr = time.perf_counter()
        raw_segments = []
        for idx_seg, seg in enumerate(segments_gen, start=1):
            raw_segments.append(seg)
            if idx_seg % 50 == 0:
                cur_min = seg.end / 60.0
                pct = (
                    f" ({min(100.0, seg.end / total_dur * 100):.1f}%)"
                    if total_dur > 0
                    else ""
                )
                elapsed_asr = time.perf_counter() - t_asr
                print(
                    f"   ⏳ 已转写 {idx_seg} 段 | 进度 {cur_min:.1f}/{total_min:.1f} 分钟{pct} | 已耗时 {elapsed_asr:.0f}s",
                    flush=True,
                )

        utterances = _split_into_fine_sentences(
            raw_segments, offset_sec=0.0, include_words=False
        )

        conn.execute("DELETE FROM movie_lines WHERE movie_name = ?", (movie_name,))
        rows_to_insert = []
        matched_spk_cnt = 0
        corrected_samples: list[tuple[str, str]] = []

        for idx, u in enumerate(utterances):
            gap_before = (
                round(u["start_sec"] - utterances[idx - 1]["end_sec"], 2)
                if idx > 0
                else None
            )
            raw_text = u["text"]
            speaker, final_text, is_corrected = align_speaker_and_proofread(
                u["start_sec"], raw_text, clauses, name_map
            )
            if speaker != "未知":
                matched_spk_cnt += 1
            if is_corrected:
                corrected_samples.append((raw_text, final_text))

            rows_to_insert.append(
                (
                    f"{movie_name}:{idx:04d}",
                    movie_name,
                    u["start_sec"],
                    u["end_sec"],
                    u["duration_sec"],
                    gap_before,
                    u["gap_after_sec"],
                    speaker,
                    final_text,
                    raw_text,
                    len(clean_alnum(final_text)),
                )
            )

        conn.executemany(
            "INSERT INTO movie_lines VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows_to_insert,
        )
        conn.execute(
            "INSERT OR REPLACE INTO indexed_movies VALUES (?, ?, ?)",
            (movie_name, mtime, len(rows_to_insert)),
        )
        conn.commit()
        print(
            f"   ✅ 《{movie_name}》完成！设备: {device_label} | 共 {len(rows_to_insert)} 句 | "
            f"贴回角色 {matched_spk_cnt} 句 | 正字纠错 {len(corrected_samples)} 句 | 耗时 {time.perf_counter() - t0:.1f}s"
        )
        for before, after in corrected_samples[:5]:
            print(f"      ✏️ 纠错示例: 「{before}」 -> 「{after}」")
    finally:
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)


def build_embeddings(conn: sqlite3.Connection, batch_size: int = 32):
    load_env()
    api_key = os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    if not api_key:
        raise ValueError("未检测到 SILICONFLOW_API_KEY，请检查 code/.env")

    rows = conn.execute(
        "SELECT line_uid, text FROM movie_lines WHERE char_count >= 2 ORDER BY line_uid"
    ).fetchall()
    if not rows:
        print("⚠️ 数据库暂无可向量化的台词。")
        return

    client = OpenAI(api_key=api_key, base_url=base_url)
    uids = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    all_vecs = []

    print(f"\n🧠 开始生成语义向量（共 {len(texts)} 句，模型 BAAI/bge-m3）...")
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model="BAAI/bge-m3", input=batch)
        all_vecs.extend([item.embedding for item in resp.data])
        if (i // batch_size) % 10 == 0 or i + batch_size >= len(texts):
            print(f"   进度: {min(i + batch_size, len(texts))}/{len(texts)}")

    mat = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.clip(norms, 1e-12, None)

    np.savez_compressed(EMB_PATH, line_uids=np.array(uids), vectors=mat)
    print(
        f"✅ 语义向量构建完毕：{EMB_PATH}（shape={mat.shape}，耗时 {time.perf_counter() - t0:.1f}s）"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", type=str, default="", help="只测试入库某一部电影")
    parser.add_argument(
        "--force", action="store_true", help="强制重新转写并覆盖已入库电影"
    )
    parser.add_argument(
        "--skip-embed", action="store_true", help="只跑 Whisper 不建向量"
    )
    args = parser.parse_args()

    conn = init_db()
    for name, asset in discover_movies().items():
        if args.movie and args.movie not in name:
            continue
        if asset.video_path and asset.video_path.exists():
            index_single_movie(
                conn, name, asset.video_path, asset.transcript_path, force=args.force
            )

    if not args.skip_embed:
        build_embeddings(conn)
    conn.close()


if __name__ == "__main__":
    main()
