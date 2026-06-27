#!/usr/bin/env python3
"""更新manifest文件，填入实际token数和大小"""
import json
import os
import glob

output_base = "/mnt/models/DATA_BIN/CPM"
manifest_file = os.path.join(output_base, "mix_manifest.json")

with open(manifest_file) as f:
    m = json.load(f)

for ds_name, ds_dir in [("fineweb-edu", "fineweb-edu-10BT"), ("cci4_zh_cc", "cci4-zh-cc-10BT")]:
    path = os.path.join(output_base, ds_dir)
    bins = sorted(glob.glob(os.path.join(path, "shard_*_text_document.bin")))
    total_bytes = sum(os.path.getsize(b) for b in bins)
    total_tokens = total_bytes // 4
    m["datasets"][ds_name]["actual_tokens_B"] = round(total_tokens / 1e9, 2)
    m["datasets"][ds_name]["actual_size_GB"] = round(total_bytes / (1024**3), 1)
    m["datasets"][ds_name]["shard_count"] = len(bins)

m["actual_total_tokens_B"] = round(sum(d.get("actual_tokens_B", 0) for d in m["datasets"].values()), 2)
m["actual_total_size_GB"] = round(sum(d.get("actual_size_GB", 0) for d in m["datasets"].values()), 1)

with open(manifest_file, "w") as f:
    json.dump(m, f, indent=2, ensure_ascii=False)

print(f"Manifest updated: {manifest_file}")
print(f"Actual total: {m['actual_total_tokens_B']}B tokens, {m['actual_total_size_GB']}GB")
