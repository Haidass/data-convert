#!/usr/bin/env python3
"""生成mix_config.json和mix_manifest.json"""
import json
import os
import sys
from datetime import datetime

sample_file = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sample_result.json"
output_base = sys.argv[2] if len(sys.argv) > 2 else "/mnt/models/DATA_BIN/CPM"
tokenizer = sys.argv[3] if len(sys.argv) > 3 else "/mnt/models/MODELS/MiniCPM"
n_subs = int(sys.argv[4]) if len(sys.argv) > 4 else 128
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 1

with open(sample_file) as f:
    data = json.load(f)
    plan = data["mix_plan"]

# 写各数据集的mix_config
for name, ds in plan["datasets"].items():
    config = {
        "dataset": name,
        "ratio": ds["ratio"],
        "target_tokens_B": ds["target_tokens_B"],
        "est_tokens_B": ds["est_tokens_B"],
        "file_count": ds["file_count"],
        "source": ds["source"],
        "output_dir": ds["output_dir"],
        "tokenizer": tokenizer,
        "n_subs": n_subs,
        "workers": workers,
        "nodes": plan["nodes"],
        "shard_plan": plan["shard_plan"].get(name, {}),
        "created_at": datetime.now().isoformat(),
    }
    if "subdir_distribution" in ds:
        config["subdir_distribution"] = ds["subdir_distribution"]

    out_file = os.path.join(ds["output_dir"], "mix_config.json")
    os.makedirs(ds["output_dir"], exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"  写入: {out_file}")

# 写总manifest
manifest = {
    "name": "fineweb-edu + CCI4_zh_cc 混合预训练数据",
    "target_total_tokens_B": plan["target_total_tokens_B"],
    "mix_ratio": "50:50",
    "datasets": {
        name: {"ratio": ds["ratio"], "tokens_B": ds["target_tokens_B"],
               "output_dir": ds["output_dir"]}
        for name, ds in plan["datasets"].items()
    },
    "nodes": plan["nodes"],
    "tokenizer": tokenizer,
    "created_at": datetime.now().isoformat(),
}
manifest_file = os.path.join(output_base, "mix_manifest.json")
with open(manifest_file, "w") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print(f"  写入: {manifest_file}")
