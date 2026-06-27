#!/usr/bin/env python3
"""创建shard软链接目录"""
import json
import os
import glob
import sys

sample_file = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sample_result.json"
cache_base = sys.argv[2] if len(sys.argv) > 2 else "/mnt/data1/tmp-mix-20bt/shard_links"

with open(sample_file) as f:
    plan = json.load(f)["mix_plan"]

cache_base = os.path.join(cache_base, "shard_links")

# fineweb-edu shards
for shard_name, shard_info in plan["shard_plan"]["fineweb-edu"].items():
    shard_dir = os.path.join(cache_base, "fineweb-edu", shard_name)
    os.makedirs(shard_dir, exist_ok=True)
    for old in glob.glob(os.path.join(shard_dir, "*")):
        os.remove(old)
    for fpath in shard_info["files"]:
        os.symlink(fpath, os.path.join(shard_dir, os.path.basename(fpath)))
    n = len(glob.glob(os.path.join(shard_dir, "*")))
    print(f"  fineweb-edu/{shard_name}: {n} files -> {shard_info['node']}")

# CCI4 shards
for shard_name, shard_info in plan["shard_plan"]["cci4_zh_cc"].items():
    shard_dir = os.path.join(cache_base, "cci4-zh-cc", shard_name)
    os.makedirs(shard_dir, exist_ok=True)
    for old in glob.glob(os.path.join(shard_dir, "*")):
        os.remove(old)
    for fpath in shard_info["files"]:
        # CCI4文件跨子目录同名，用子目录名做前缀
        parent = os.path.basename(os.path.dirname(fpath))
        link_name = f"{parent}_{os.path.basename(fpath)}"
        os.symlink(fpath, os.path.join(shard_dir, link_name))
    n = len(glob.glob(os.path.join(shard_dir, "*")))
    print(f"  cci4-zh-cc/{shard_name}: {n} files -> {shard_info['node']}")

print("SHARD_PREP_DONE")
