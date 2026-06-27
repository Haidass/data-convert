#!/usr/bin/env python3
"""快速统计数据集信息"""
import pyarrow.parquet as pq
import glob, os

# 1. fineweb-edu token_count
files = sorted(glob.glob("/mnt/models/DATA_INIT/fineweb-edu/sample/10BT/*.parquet"))
total_tokens = 0
total_rows = 0
for f in files:
    t = pq.read_table(f, columns=["token_count"])
    import pyarrow.compute as pc
    total_tokens += int(pc.sum(t["token_count"]).as_py())
    total_rows += t.num_rows
print(f"fineweb-edu: {len(files)} files, {total_rows:,} rows, {total_tokens:,} tokens ({total_tokens/1e9:.2f}B)")

# 2. CCI4 file count and size per subdir
for subdir in ["zh_cc-high-loss0", "zh_cc-high-loss1", "zh_cc-high-loss2"]:
    flist = sorted(glob.glob(f"/mnt/models/DATA_INIT/CCI4_zh_cc/{subdir}/*.jsonl"))
    total_size = sum(os.path.getsize(f) for f in flist)
    print(f"CCI4 {subdir}: {len(flist)} files, {total_size/(1024**3):.1f}GB")

# 3. Sample CCI4 to estimate tokens per GB
import json
sample_file = sorted(glob.glob("/mnt/models/DATA_INIT/CCI4_zh_cc/zh_cc-high-loss0/*.jsonl"))[0]
sample_size = os.path.getsize(sample_file)
# Read first 1000 lines
texts = []
with open(sample_file) as f:
    for i, line in enumerate(f):
        if i >= 1000:
            break
        d = json.loads(line)
        texts.append(d.get("text", ""))

# Estimate bytes per line and lines per file
total_text_bytes = sum(len(t.encode("utf-8")) for t in texts)
avg_bytes_per_line = total_text_bytes / len(texts)
# Rough estimate: for MiniCPM tokenizer, Chinese text ~0.3 tokens/byte, English ~0.25 tokens/byte
est_tokens_per_line = avg_bytes_per_line * 0.3
# Count lines in file (estimate from file size / avg line size)
with open(sample_file) as f:
    for i, _ in enumerate(f):
        pass
    lines_in_file = i + 1

est_tokens_per_file = lines_in_file * est_tokens_per_line
print(f"CCI4 sample: {len(texts)} lines, avg {avg_bytes_per_line:.0f} bytes/line, ~{est_tokens_per_line:.0f} tokens/line")
print(f"CCI4 file: {lines_in_file:,} lines, ~{est_tokens_per_file/1e9:.2f}B tokens/file")

# Total CCI4 estimate
all_files = glob.glob("/mnt/models/DATA_INIT/CCI4_zh_cc/zh_cc-high-loss*/*.jsonl")
total_est_tokens = len(all_files) * est_tokens_per_file
print(f"CCI4 total: {len(all_files)} files, ~{total_est_tokens/1e9:.1f}B tokens estimated")

# How many files for 10B tokens
files_needed = int(10e9 / est_tokens_per_file) + 1
print(f"For 10B tokens: need ~{files_needed} files out of {len(all_files)}")
