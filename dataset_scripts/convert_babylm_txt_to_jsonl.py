#!/usr/bin/env python3
"""
将 BabyLM (Cambridge CLIMB) clean/100M 的 txt 文件转成 JSONL。
按每个文件的结构特点做文档切分:
  - cbt.txt:            按 _book_title_ 标记切分
  - gutenberg.txt:      按 chapter/part/book 标题行切分
  - children_stories.txt: 按短标题行(<=40字符,小写,无引号开头)切分
  - open_subtitles.txt:  每行=1文档(独立字幕块)
  - wikipedia.txt:       每行=1文档(独立文章段落)
  - simple_wikipedia.txt:每行=1文档
  - qed.txt:             每行=1文档
  - bnc_spoken.txt:      连续行合并到~4096字符
  - aochildes.txt:       连续行合并到~4096字符
  - switchboard.txt:     连续行合并到~4096字符
"""
import json
import os
import re
import sys
from pathlib import Path

FNAME = "filename"  # placeholder

# 每个文件的切分策略
SPLIT_STRATEGY = {
    "cbt.txt": "book_title",
    "gutenberg.txt": "chunk_8192",
    "children_stories.txt": "chunk_8192",
    "open_subtitles.txt": "per_line",
    "bnc_spoken.txt": "chunk_4096",
    "aochildes.txt": "chunk_4096",
    "switchboard.txt": "chunk_4096",
}

CHUNK_TARGET = 4096  # 合并目标字符数

# 需要清洗的字符映射
CLEAN_MAP = {
    "\u2018": "'", "\u2019": "'",  # 弯引号→直引号
    "\u201c": '"', "\u201d": '"',  # 弯双引号→直双引号
    "\u2013": "-", "\u2014": "-",  # en/em dash→hyphen
    "\u2026": "...",               # 省略号
    "\xa0": " ",                    # 不间断空格→普通空格
    "\u00b4": "'",                  # acute accent
    "\u02bc": "'",                  # modifier apostrophe
}

# 需要跳过的行模式
import re as _re
_SKIP_PATTERNS = [
    _re.compile(r'^\d{2}:\d{2}:\d{2}'),  # 字幕时间戳行
    _re.compile(r'^[\d.\s,]+$'),          # 纯数字行 (≤50字符)
    _re.compile(r'^\d+\s+\d{2}:\d{2}'),  # 字幕编号+时间戳
]


def clean_line(line):
    """清洗单行文本"""
    # 字符替换
    for old, new in CLEAN_MAP.items():
        line = line.replace(old, new)
    # 移除零宽字符
    line = line.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    # 移除 --gt; 残留
    line = line.replace("--gt;", "->").replace("-->", "->")
    return line


def should_skip(line):
    """判断是否跳过该行"""
    ls = line.strip()
    if not ls:
        return True
    if len(ls) < 10 and _re.match(r'^[\d.\s,]+$', ls):
        return True  # 纯数字短行
    for p in _SKIP_PATTERNS:
        if p.match(ls) and len(ls) < 50:
            return True
    return False


def is_filename_header(line, fname):
    return line.strip() == fname


def is_chapter_title(line):
    """检测 gutenberg.txt 中的章节/书标题行"""
    ls = line.strip().lower()
    if len(ls) > 60 or len(ls) < 3:
        return False
    patterns = [
        r"^chapter\s+[ivxlc0-9]+",
        r"^part\s+(the\s+)?[ivxlc0-9]+",
        r"^book\s+[ivxlc0-9]+",
        r"^chapter\s+\d+",
        r"^chapter\s+one\b",
        r"^chapter\s+two\b",
        r"^chapter\s+three\b",
        r"^chapter\s+four\b",
        r"^chapter\s+five\b",
        r"^chapter\s+six\b",
        r"^chapter\s+seven\b",
        r"^chapter\s+eight\b",
        r"^chapter\s+nine\b",
        r"^chapter\s+ten\b",
        r"^chapter\s+eleven\b",
        r"^chapter\s+twelve\b",
        r"^chapter\s+twenty\s+\w+",
        r"^part\s+[ivxlc]+[.—]",
        r"^part\s+the\s+(first|second|third|fourth)",
        r"^book\s+[ivxlc]+[.—]",
    ]
    for p in patterns:
        if re.match(p, ls):
            return True
    return False


def is_story_title(line):
    """检测 children_stories.txt 中的故事标题行"""
    ls = line.strip()
    if len(ls) > 40 or len(ls) < 3:
        return False
    # 跳过引号开头的对话行
    if ls.startswith('"') or ls.startswith('"') or ls.startswith("'") or ls.startswith("'"):
        return False
    # 跳过纯数字
    if ls.replace(".", "").replace(",", "").isdigit():
        return False
    # 标题特征: 全小写, 以句号结尾或无标点, 不含引号
    if ls == ls.lower() and not any(c in ls for c in '?;:'):
        # 排除明显是对话的短行 (含 "said", "?", "!" 等)
        if any(w in ls for w in ["said", "asked", "cried", "replied", "exclaimed"]):
            return False
        # 含标点的不是标题 (除了末尾的句号)
        clean = ls.rstrip(".")
        if clean == clean.lower() and " " in clean:
            return True
        # 单词标题 (如 "rumpelstiltzkin", "fay.", "horror!")
        if " " not in clean and len(clean) >= 3:
            return True
    return False


def convert_file(txt_path, jsonl_path, strategy):
    """按策略转换单个文件"""
    fname = os.path.basename(txt_path)
    
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()
    
    # 去掉文件名标题行, 清洗, 跳过垃圾行
    lines = []
    for l in raw_lines:
        if is_filename_header(l, fname):
            continue
        l = l.rstrip("\n").rstrip("\r")
        l = clean_line(l)
        if should_skip(l):
            continue
        lines.append(l)
    
    docs = []
    
    if strategy == "book_title":
        # cbt.txt: 按 _book_title_ 切分
        current = []
        for line in lines:
            if line.strip().startswith("_book_title_"):
                if current:
                    docs.append("\n".join(current).strip())
                current = []
            else:
                current.append(line)
        if current:
            docs.append("\n".join(current).strip())
    
    elif strategy == "chapter":
        # gutenberg.txt: 按 chapter/part/book 标题切分
        current = []
        for line in lines:
            if is_chapter_title(line):
                if current:
                    docs.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            docs.append("\n".join(current).strip())
    
    elif strategy == "story_title":
        # children_stories.txt: 按故事标题切分
        current = []
        for line in lines:
            if is_story_title(line) and current:
                docs.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            docs.append("\n".join(current).strip())
    
    elif strategy == "per_line":
        # 每行=1文档
        for line in lines:
            if line.strip():
                docs.append(line.strip())
    
    elif strategy in ("chunk_4096", "chunk_8192"):
        # 连续行合并到目标字符数
        target = 8192 if "8192" in strategy else 4096
        current = []
        current_len = 0
        for line in lines:
            if not line.strip():
                continue
            if current_len + len(line) > target and current:
                docs.append("\n".join(current).strip())
                current = [line]
                current_len = len(line)
            else:
                current.append(line)
                current_len += len(line) + 1  # +1 for \n
        if current:
            docs.append("\n".join(current).strip())
    
    # 写出
    n_docs = 0
    n_chars = 0
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for doc in docs:
            doc = doc.strip()
            if not doc:
                continue
            fout.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
            n_docs += 1
            n_chars += len(doc)
    
    return n_docs, n_chars


def main():
    parser = argparse.ArgumentParser(description="Convert BabyLM txt to JSONL with per-file strategies")
    parser.add_argument("--input", required=True, help="Input directory with .txt files")
    parser.add_argument("--output", required=True, help="Output directory for .jsonl files")
    args = parser.parse_args()
    
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    txt_files = sorted(in_dir.glob("*.txt"))
    # Skip files not in our strategy (e.g. wikipedia, qed — already have similar data)
    txt_files = [tf for tf in txt_files if tf.name in SPLIT_STRATEGY]
    if not txt_files:
        print(f"ERROR: no .txt files found in {in_dir}")
        sys.exit(1)
    
    print(f"Found {len(txt_files)} txt files in {in_dir}")
    print(f"Output dir: {out_dir}\n")
    print(f"{'file':<30s} {'strategy':<15s} {'docs':>8s} {'chars':>12s} {'~tokens':>10s}")
    print("-" * 80)
    
    total_docs = 0
    total_chars = 0
    for tf in txt_files:
        strategy = SPLIT_STRATEGY.get(tf.name, "per_line")
        jf = out_dir / (tf.stem + ".jsonl")
        n_docs, n_chars = convert_file(str(tf), str(jf), strategy)
        est_tokens = int(n_chars / 5.5 * 1.35)
        print(f"  {tf.name:<28s} {strategy:<15s} {n_docs:>8d} {n_chars:>12d} {est_tokens/1e6:>8.1f}M")
        total_docs += n_docs
        total_chars += n_chars
    
    est_total = int(total_chars / 5.5 * 1.35)
    print("-" * 80)
    print(f"  {'TOTAL':<28s} {'':15s} {total_docs:>8d} {total_chars:>12d} {est_total/1e6:>8.1f}M")
    print(f"\nOutput: {out_dir}")


if __name__ == "__main__":
    import argparse
    main()
