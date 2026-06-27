#!/usr/bin/env python3
"""
采样预览脚本 - 在Docker容器内运行
对fineweb-edu和CCI4各采样1000条，tokenize后生成统计报告
"""
import json
import os
import glob
import sys
import statistics

def percentile(data, p):
    if not data:
        return 0
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    f = int(k)
    c = k - f
    if f + 1 < len(s):
        return s[f] + (s[f+1] - s[f]) * c
    return s[f]

def main():
    tokenizer_path = "/mnt/models/MODELS/MiniCPM"
    
    # 从环境变量获取采样数量
    sample_count = int(os.environ.get("SAMPLE_COUNT", "1000"))
    
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    from datasets import load_dataset
    
    results = {}
    
    # === 1. fineweb-edu 采样 ===
    print("\n" + "="*60)
    print("采样 fineweb-edu/sample/10BT")
    print("="*60)
    
    fw_files = sorted(glob.glob("/mnt/models/DATA_INIT/fineweb-edu/sample/10BT/*.parquet"))
    ds = load_dataset("parquet", data_files=fw_files[:2], split="train", streaming=True)
    
    fw_samples = []
    fw_token_counts = []
    for i, item in enumerate(ds):
        if i >= sample_count:
            break
        text = item.get("text", "")
        tc = item.get("token_count", 0)
        if tc and tc > 0:
            fw_token_counts.append(tc)
        else:
            fw_token_counts.append(len(tokenizer.encode(text)))
        fw_samples.append({"text": text[:500], "token_count": tc})
    
    # fineweb-edu总token数(从parquet元数据)
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    total_fw_tokens = 0
    for f in fw_files:
        t = pq.read_table(f, columns=["token_count"])
        total_fw_tokens += int(pc.sum(t["token_count"]).as_py())
    
    results["fineweb-edu"] = {
        "files": len(fw_files),
        "total_tokens": total_fw_tokens,
        "total_tokens_B": round(total_fw_tokens / 1e9, 2),
        "sample_count": len(fw_samples),
        "avg_tokens_per_row": round(statistics.mean(fw_token_counts), 1) if fw_token_counts else 0,
        "median_tokens": int(statistics.median(fw_token_counts)) if fw_token_counts else 0,
        "p25": int(percentile(fw_token_counts, 25)),
        "p75": int(percentile(fw_token_counts, 75)),
        "p95": int(percentile(fw_token_counts, 95)),
        "sample_preview": fw_samples[:3],
    }
    print(f"  文件数: {len(fw_files)}")
    print(f"  总tokens: {total_fw_tokens/1e9:.2f}B")
    print(f"  采样: {len(fw_samples)}条")
    print(f"  平均tokens/条: {results['fineweb-edu']['avg_tokens_per_row']}")
    
    # === 2. CCI4 采样 ===
    print("\n" + "="*60)
    print("采样 CCI4_zh_cc")
    print("="*60)
    
    cci_files = []
    for subdir in ["zh_cc-high-loss0", "zh_cc-high-loss1", "zh_cc-high-loss2"]:
        cci_files.extend(sorted(glob.glob(f"/mnt/models/DATA_INIT/CCI4_zh_cc/{subdir}/*.jsonl")))
    
    # 从第一个文件采样
    ds2 = load_dataset("json", data_files=cci_files[:1], split="train", streaming=True)
    
    cci_samples = []
    cci_token_counts = []
    for i, item in enumerate(ds2):
        if i >= sample_count:
            break
        text = item.get("text", "")
        tokens = len(tokenizer.encode(text))
        cci_token_counts.append(tokens)
        cci_samples.append({"text": text[:500], "tokens": tokens})
    
    # 估算CCI4总tokens
    avg_tokens = statistics.mean(cci_token_counts) if cci_token_counts else 0
    # 估算每个文件的行数
    import subprocess
    first_file = cci_files[0]
    result = subprocess.run(["wc", "-l", first_file], capture_output=True, text=True)
    lines_per_file = int(result.stdout.split()[0]) if result.returncode == 0 else 400000
    est_tokens_per_file = lines_per_file * avg_tokens
    total_est_tokens = len(cci_files) * est_tokens_per_file
    files_for_10b = int(10e9 / est_tokens_per_file) + 1
    
    results["cci4_zh_cc"] = {
        "files": len(cci_files),
        "total_size_GB": round(sum(os.path.getsize(f) for f in cci_files) / (1024**3), 1),
        "est_total_tokens_B": round(total_est_tokens / 1e9, 1),
        "est_tokens_per_file_B": round(est_tokens_per_file / 1e9, 3),
        "files_for_10B": files_for_10b,
        "sample_count": len(cci_samples),
        "avg_tokens_per_row": round(avg_tokens, 1),
        "median_tokens": int(statistics.median(cci_token_counts)) if cci_token_counts else 0,
        "p25": int(percentile(cci_token_counts, 25)),
        "p75": int(percentile(cci_token_counts, 75)),
        "p95": int(percentile(cci_token_counts, 95)),
        "sample_preview": cci_samples[:3],
    }
    print(f"  文件数: {len(cci_files)}")
    print(f"  总大小: {results['cci4_zh_cc']['total_size_GB']}GB")
    print(f"  估算总tokens: {results['cci4_zh_cc']['est_total_tokens_B']}B")
    print(f"  10B tokens需要: ~{files_for_10b}个文件")
    print(f"  平均tokens/条: {results['cci4_zh_cc']['avg_tokens_per_row']}")
    
    # === 3. 混合方案 ===
    print("\n" + "="*60)
    print("混合方案")
    print("="*60)
    
    # CCI4文件选择: 按子目录比例分配
    loss0_files = sorted(glob.glob("/mnt/models/DATA_INIT/CCI4_zh_cc/zh_cc-high-loss0/*.jsonl"))
    loss1_files = sorted(glob.glob("/mnt/models/DATA_INIT/CCI4_zh_cc/zh_cc-high-loss1/*.jsonl"))
    loss2_files = sorted(glob.glob("/mnt/models/DATA_INIT/CCI4_zh_cc/zh_cc-high-loss2/*.jsonl"))
    
    n0 = max(1, round(files_for_10b * len(loss0_files) / len(cci_files)))
    n1 = max(1, round(files_for_10b * len(loss1_files) / len(cci_files)))
    n2 = max(1, files_for_10b - n0 - n1)
    
    selected_cci = loss0_files[:n0] + loss1_files[:n1] + loss2_files[:n2]
    
    mix_plan = {
        "target_total_tokens_B": 20,
        "datasets": {
            "fineweb-edu": {
                "ratio": 0.50,
                "target_tokens_B": 10,
                "source": "/mnt/models/DATA_INIT/fineweb-edu/sample/10BT/",
                "files": fw_files,
                "file_count": len(fw_files),
                "est_tokens_B": round(total_fw_tokens / 1e9, 2),
                "output_dir": "/mnt/models/DATA_BIN/CPM/fineweb-edu-10BT/",
            },
            "cci4_zh_cc": {
                "ratio": 0.50,
                "target_tokens_B": 10,
                "source": "/mnt/models/DATA_INIT/CCI4_zh_cc/",
                "files": selected_cci,
                "file_count": len(selected_cci),
                "est_tokens_B": round(len(selected_cci) * est_tokens_per_file / 1e9, 2),
                "subdir_distribution": {
                    "loss0": n0,
                    "loss1": n1,
                    "loss2": n2,
                },
                "output_dir": "/mnt/models/DATA_BIN/CPM/cci4-zh-cc-10BT/",
            },
        },
        "nodes": {
            "node_0": {"host": "110.129.0.16", "alias": "gpu-server-02"},
            "node_1": {"host": "110.129.0.7", "alias": "gpu-server-06"},
        },
        "shard_plan": {
            "fineweb-edu": {
                "shard_000": {"node": "node_0", "files": fw_files[:7]},
                "shard_001": {"node": "node_1", "files": fw_files[7:]},
            },
            "cci4_zh_cc": {
                "shard_000": {"node": "node_0", "files": selected_cci[:len(selected_cci)//2]},
                "shard_001": {"node": "node_1", "files": selected_cci[len(selected_cci)//2:]},
            },
        },
    }
    
    print(f"  目标总量: 20B tokens (各10B)")
    print(f"  fineweb-edu: {len(fw_files)}文件, ~{total_fw_tokens/1e9:.1f}B tokens")
    print(f"  CCI4: {len(selected_cci)}文件 (loss0:{n0} loss1:{n1} loss2:{n2}), ~{len(selected_cci)*est_tokens_per_file/1e9:.1f}B tokens")
    print(f"  节点0 (.16): fineweb shard_000 (7文件) + CCI4 shard_000 ({len(selected_cci)//2}文件)")
    print(f"  节点1 (.7):  fineweb shard_001 (7文件) + CCI4 shard_001 ({len(selected_cci)-len(selected_cci)//2}文件)")
    
    # 输出JSON结果
    output_file = os.environ.get("SAMPLE_OUTPUT", "/tmp/sample_result.json")
    with open(output_file, "w") as f:
        json.dump({"analysis": results, "mix_plan": mix_plan}, f, indent=2, ensure_ascii=False)
    
    print(f"\n采样结果已保存: {output_file}")
    print("SAMPLE_DONE")

if __name__ == "__main__":
    main()
