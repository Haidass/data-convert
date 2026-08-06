#!/usr/bin/env python3
"""
data-convert 主入口

用法:
  python run.py <config.yaml>              # 完整流程: 采样->确认->转换->验证
  python run.py <config.yaml> --sample-only # 仅采样
  python run.py <config.yaml> --skip-sample # 跳过采样直接转换
  python run.py <config.yaml> --resume      # 增量续转(跳过已完成shard)

配置文件示例见 configs/ 目录。
"""
import argparse
import json
import os
import sys
import time
import glob
import subprocess
import statistics
import threading
from pathlib import Path
from datetime import datetime

# ============================================================================
# 配置加载
# ============================================================================

def load_config(yaml_path):
    import yaml
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    _validate(cfg)
    return cfg

def _validate(cfg):
    assert "datasets" in cfg, "配置缺少 datasets"
    assert "output" in cfg, "配置缺少 output"
    assert "runtime" in cfg, "配置缺少 runtime"
    assert "nodes" in cfg, "配置缺少 nodes"
    cfg.setdefault("mix", {})
    cfg.setdefault("sampling", {"count": 1000, "wait_confirm": True,
                                "method": "first_n", "per_file_count": 0,
                                "text_preview_length": 500, "output": ""})
    cfg.setdefault("parallel", {"n_subs": "auto", "workers": 1, "shards_per_node": 1})
    cfg.setdefault("monitor", {"enabled": True})

# ============================================================================
# Docker/SSH 工具
# ============================================================================

# Docker容器内激活ms环境的一行命令（固定不变，用户不需要关心）
_DOCKER_ENV = (
    "source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && "
    "export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:"
    "/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH && "
    "source /root/miniconda3/etc/profile.d/conda.sh && "
    "conda activate ms && "
    "export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && "
    "export HOME=/mnt/models && "
    "export HF_HOME=/mnt/models/huggingface_cache && "
    "export HF_DATASETS_CACHE=/mnt/models/huggingface_cache && "
    "export HF_HUB_OFFLINE=1 && "
    "export TRANSFORMERS_OFFLINE=1 && "
    "export XDG_CACHE_HOME=/mnt/models/.cache"
)

def docker_exec(container, cmd, workdir=None, host="localhost", user="root", stream=False):
    """在Docker容器内执行命令。host=localhost用docker exec，否则SSH+docker exec。
    stream=True时实时输出到终端，不缓冲（适合长时间运行的采样等交互式场景）。"""
    full_cmd = f"bash -c '{_DOCKER_ENV} && cd {workdir or '.'} && {cmd}'"
    if host == "localhost":
        return subprocess.run(
            ["docker", "exec", "-w", workdir or "/", container, "bash", "-c",
             f"{_DOCKER_ENV} && {cmd}"],
            capture_output=not stream, text=True, timeout=3600
        )
    else:
        ssh_cmd = f"docker exec -w '{workdir}' {container} bash -c \"{_DOCKER_ENV} && {cmd}\""
        return subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no",
             f"{user}@{host}", ssh_cmd],
            capture_output=not stream, text=True, timeout=3600
        )

def ssh_run(host, user, cmd, background=False):
    """在远程节点上执行shell命令。"""
    args = ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no", f"{user}@{host}"]
    if background:
        args.append(cmd + " &")
    else:
        args.append(cmd)
    return subprocess.run(args, capture_output=True, text=True, timeout=3600)

def check_node(host, user, container):
    """检查节点存活和Docker容器状态。"""
    r = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no", f"{user}@{host}", "echo ok"],
        capture_output=True, text=True, timeout=10
    )
    if r.returncode != 0:
        return False, "不可达"
    r2 = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", f"{user}@{host}", f"docker inspect -f '{{{{.State.Running}}}}' {container}"],
        capture_output=True, text=True, timeout=10
    )
    if r2.stdout.strip() != "true":
        subprocess.run(["ssh", f"{user}@{host}", f"docker start {container}"], timeout=15)
        time.sleep(2)
    return True, "OK"

def check_node_prerequisites(node, rt, out_base):
    """全面检查节点前置条件: SSH/Docker/conda ms/挂载/CANN/驱动/磁盘空间。
    返回 (all_ok, [(check_name, ok, detail)]) 。"""
    host = node["host"]
    user = node["user"]
    container = rt["docker"]
    cache_dir = rt["cache_dir"]
    is_local = (host == "localhost" or host in _local_ips())

    def _ssh_cmd(cmd_str):
        """在节点上执行shell命令(本地或SSH)。返回 (returncode, stdout)。"""
        if is_local:
            r = subprocess.run(["bash", "-c", cmd_str], capture_output=True, text=True, timeout=15)
        else:
            r = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no", f"{user}@{host}", cmd_str],
                capture_output=True, text=True, timeout=15
            )
        return r.returncode, r.stdout.strip()

    def _docker_cmd(cmd_str):
        """在节点Docker容器内执行命令。返回 (returncode, stdout)。"""
        return _ssh_cmd(f"docker exec {container} bash -c '{cmd_str}'")

    checks = []

    # 1. SSH连通性
    rc, out = _ssh_cmd("echo ok")
    if rc != 0:
        return False, [("SSH", False, "不可达")]
    checks.append(("SSH", True, "OK"))

    # 2. Docker容器运行状态
    rc, out = _ssh_cmd(f"docker inspect -f '{{{{.State.Running}}}}' {container}")
    if rc != 0 or out != "true":
        # 尝试启动
        _ssh_cmd(f"docker start {container}")
        time.sleep(2)
        rc, out = _ssh_cmd(f"docker inspect -f '{{{{.State.Running}}}}' {container}")
    if rc != 0 or out != "true":
        checks.append(("Docker", False, f"容器{container}未运行且无法启动"))
        return False, checks  # 后续检查都依赖容器,直接返回
    checks.append(("Docker", True, f"容器{container}运行中"))

    # 3. conda ms环境(必须包含pyarrow/datasets/transformers)
    rc, out = _docker_cmd("test -d /root/miniconda3/envs/ms && echo OK")
    if rc != 0 or "OK" not in out:
        checks.append(("conda ms", False, "缺少conda ms环境(需pyarrow/datasets/transformers)"))
    else:
        checks.append(("conda ms", True, "OK"))

    # 4. 挂载目录(/mnt和/mnt/data1必须在容器内可见)
    rc, out = _docker_cmd("test -d /mnt/models && test -d /mnt/data1 && echo OK")
    if "OK" not in out:
        checks.append(("挂载", False, "/mnt或/mnt/data1未挂载到容器"))
    else:
        checks.append(("挂载", True, "/mnt和/mnt/data1已挂载"))

    # 5. CANN工具包(set_env.sh提供libhccl.so等)
    rc, out = _docker_cmd("test -f /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && echo OK")
    if "OK" not in out:
        checks.append(("CANN", False, "缺少CANN工具包(set_env.sh)"))
    else:
        checks.append(("CANN", True, "OK"))

    # 6. NPU驱动库(libascend_hal.so等)
    rc, out = _docker_cmd("test -d /usr/local/Ascend/driver/lib64 && echo OK")
    if "OK" not in out:
        checks.append(("驱动库", False, "缺少NPU驱动库(libascend_hal.so)"))
    else:
        checks.append(("驱动库", True, "OK"))

    # 7. 缓存目录磁盘空间
    cache_avail = _get_disk_avail(cache_dir, host, user)
    cache_gb = _parse_size_to_gb(cache_avail)
    checks.append(("缓存空间", cache_gb > 0, f"{cache_avail} [{cache_dir}]"))

    # 8. 输出目录磁盘空间
    output_avail = _get_disk_avail(out_base, host, user)
    output_gb = _parse_size_to_gb(output_avail)
    checks.append(("输出空间", output_gb > 0, f"{output_avail} [{out_base}]"))

    all_ok = all(ok for _, ok, _ in checks)
    return all_ok, checks

# ============================================================================
# 采样
# ============================================================================

def run_sampling(cfg):
    """对所有数据集采样，生成统计报告，等待用户确认。"""
    rt = cfg["runtime"]
    results = {}
    
    for ds_name, ds_cfg in cfg["datasets"].items():
        print(f"\n{'='*60}")
        print(f"采样: {ds_name}")
        print(f"{'='*60}")
        
        # 在Docker内运行采样脚本
        script = _gen_sample_script(ds_name, ds_cfg, rt, cfg["sampling"])
        script_path = f"/tmp/sample_{ds_name}.py"
        with open(script_path, "w") as f:
            f.write(script)
        subprocess.run(["docker", "cp", script_path, f"{rt['docker']}:/tmp/sample.py"])
        
        print("采样脚本运行中（实时输出）:")
        r = docker_exec(
            rt["docker"], f"python3 -u /tmp/sample.py",
            workdir=rt["mindspeed_dir"], stream=True
        )
        if r.returncode != 0:
            print(f"[WARN] 采样失败 (exit={r.returncode})")
        
        # 读取结果
        result_path = cfg["sampling"].get("output") or os.path.join(rt["log_dir"], f"sample_{ds_name}.json")
        if os.path.exists(result_path):
            with open(result_path) as f:
                results[ds_name] = json.load(f)
    
    # 显示混合方案
    _print_mix_plan(cfg, results)
    
    if cfg["sampling"].get("wait_confirm"):
        ans = input("\n确认以上方案并开始转换? [y/N]: ")
        if ans.lower() != "y":
            print("用户取消。")
            sys.exit(0)
    
    return results

def _gen_sample_script(ds_name, ds_cfg, rt, sampling_cfg):
    """生成采样Python脚本。支持 first_n / per_file / global 三种采样方式。"""
    count = sampling_cfg.get("count", 1000)
    method = sampling_cfg.get("method", "first_n")
    per_file_count = sampling_cfg.get("per_file_count", 0)
    preview_len = sampling_cfg.get("text_preview_length", 500)
    output_path = sampling_cfg.get("output") or os.path.join(rt["log_dir"], f"sample_{ds_name}.json")

    # --- glob code ---
    subdirs = ds_cfg.get("subdirs", [])
    if subdirs:
        glob_code = "subdirs = %r\n" % subdirs
        glob_code += "files = []\n"
        glob_code += "for sd in subdirs:\n"
        glob_code += "    files.extend(sorted(glob.glob(os.path.join(%r, sd, '*.%s'))))\n" % (ds_cfg['input'], ds_cfg['format'])
    else:
        glob_code = "files = sorted(glob.glob(os.path.join(%r, '**', '*.%s'), recursive=True))\n" % (ds_cfg['input'], ds_cfg['format'])

    # --- method-specific sampling code ---
    fmt = ds_cfg.get('format', 'parquet')

    if method == "per_file":
        if per_file_count > 0:
            per_file_val = str(per_file_count)
        else:
            per_file_val = "max(1, %d // len(files))" % count

        if fmt == "jsonl":
            sampling_code = '''
_t0 = time.time()
import json as _json
PER_FILE = __PER_FILE__
_log(f"Step 3/5: Sampling {PER_FILE} rows/file from each of {len(files)} files (total ~{PER_FILE * len(files)})...")
samples = []
token_counts = []
for fi, fpath in enumerate(files):
    try:
        fsize = os.path.getsize(fpath)
        lines = []
        for _attempt in range(3):
            offset = random.randint(0, max(0, fsize - 1048576))
            with open(fpath, 'rb') as fh:
                fh.seek(offset)
                if offset > 0:
                    fh.readline()
                while len(lines) < PER_FILE:
                    line = fh.readline()
                    if not line:
                        break
                    lines.append(line.decode('utf-8', errors='replace'))
            if len(lines) >= PER_FILE:
                break
        for line in lines[:PER_FILE]:
            row = _json.loads(line)
            text = row.get("__TEXT_FIELD__", "") or ""
            score = str(row.get("score", ""))
            source = str(row.get("source", ""))
            token_counts.append(len(tok.encode(text)))
            samples.append({"text": text[:__PREVIEW_LEN__], "score": score, "source": source, "file": os.path.basename(fpath)})
    except Exception as e:
        _log(f"  [WARN] file {fi+1} failed: {e}")
    if (fi+1) % 10 == 0:
        _log(f"  Sampled from {fi+1}/{len(files)} files, {len(samples)} total samples...")
avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Done: {len(token_counts)} samples from {len(files)} files, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")
'''.replace("__PER_FILE__", per_file_val)
        else:
            sampling_code = '''
_t0 = time.time()
import pyarrow.parquet as pq
PER_FILE = __PER_FILE__
_log(f"Step 3/5: Sampling {PER_FILE} rows/file from each of {len(files)} files (total ~{PER_FILE * len(files)})...")
samples = []
token_counts = []
for fi, fpath in enumerate(files):
    try:
        pf = pq.ParquetFile(fpath)
        nrg = pf.metadata.num_row_groups
        rg = random.randint(0, max(0, nrg - 1))
        _schema = pf.schema_arrow
        _cols = ["__TEXT_FIELD__"]
        if "score" in _schema.names: _cols.append("score")
        if "source" in _schema.names: _cols.append("source")
        table = pf.read_row_group(rg, columns=_cols)
        nrows = len(table)
        n_sample = min(PER_FILE, nrows)
        indices = sorted(random.sample(range(nrows), n_sample))
        col_text = table.column("__TEXT_FIELD__")
        col_score = table.column("score") if "score" in table.column_names else None
        col_source = table.column("source") if "source" in table.column_names else None
        for idx in indices:
            text = col_text[idx].as_py() or ""
            score = str(col_score[idx].as_py()) if col_score else ""
            source = str(col_source[idx].as_py()) if col_source else ""
            token_counts.append(len(tok.encode(text)))
            samples.append({"text": text[:__PREVIEW_LEN__], "score": score, "source": source, "file": os.path.basename(fpath)})
    except Exception as e:
        _log(f"  [WARN] file {fi+1} failed: {e}")
    if (fi+1) % 10 == 0:
        _log(f"  Sampled from {fi+1}/{len(files)} files, {len(samples)} total samples...")
avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Done: {len(token_counts)} samples from {len(files)} files, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")
'''.replace("__PER_FILE__", per_file_val)

    elif method == "global":
        if fmt == "jsonl":
            sampling_code = '''
_t0 = time.time()
import json as _json
TARGET = __COUNT__
_log(f"Step 3/5: Reservoir sampling {TARGET} rows across all {len(files)} files...")
reservoir = []
total_seen = 0
for fi, fpath in enumerate(files):
    try:
        fsize = os.path.getsize(fpath)
        offset = random.randint(0, max(0, fsize - 5242880))
        with open(fpath, 'rb') as fh:
            fh.seek(offset)
            if offset > 0:
                fh.readline()
            for raw_line in fh:
                total_seen += 1
                line = raw_line.decode('utf-8', errors='replace')
                if len(reservoir) < TARGET:
                    reservoir.append(line)
                else:
                    j = random.randint(0, total_seen - 1)
                    if j < TARGET:
                        reservoir[j] = line
    except Exception as e:
        pass
    if (fi+1) % 20 == 0:
        _log(f"  Scanned {fi+1}/{len(files)} files, seen {total_seen} rows, reservoir={len(reservoir)}")
_log(f"  Reservoir done: {len(reservoir)} from {total_seen} rows ({time.time()-_t0:.1f}s)")
samples = []
token_counts = []
for line in reservoir:
    row = _json.loads(line)
    text = row.get("__TEXT_FIELD__", "") or ""
    token_counts.append(len(tok.encode(text)))
    samples.append({"text": text[:__PREVIEW_LEN__], "score": str(row.get("score", "")), "source": str(row.get("source", ""))})
avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Tokenized {len(token_counts)} reservoir samples, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")
'''
        else:
            sampling_code = '''
_t0 = time.time()
import pyarrow.parquet as pq
TARGET = __COUNT__
_log(f"Step 3/5: Reservoir sampling {TARGET} rows across all {len(files)} files...")
reservoir = []
total_seen = 0
for fi, fpath in enumerate(files):
    try:
        pf = pq.ParquetFile(fpath)
        nrg = pf.metadata.num_row_groups
        rg = random.randint(0, max(0, nrg - 1))
        _schema = pf.schema_arrow
        _cols = ["__TEXT_FIELD__"]
        if "score" in _schema.names: _cols.append("score")
        if "source" in _schema.names: _cols.append("source")
        table = pf.read_row_group(rg, columns=_cols)
        for row in table.to_pylist():
            total_seen += 1
            text = row.get("__TEXT_FIELD__", "") or ""
            if len(reservoir) < TARGET:
                reservoir.append((text, str(row.get("score", "")), str(row.get("source", ""))))
            else:
                j = random.randint(0, total_seen - 1)
                if j < TARGET:
                    reservoir[j] = (text, str(row.get("score", "")), str(row.get("source", "")))
    except Exception as e:
        pass
    if (fi+1) % 20 == 0:
        _log(f"  Scanned {fi+1}/{len(files)} files, seen {total_seen} rows, reservoir={len(reservoir)}")
_log(f"  Reservoir done: {len(reservoir)} from {total_seen} rows ({time.time()-_t0:.1f}s)")
samples = []
token_counts = []
for text, score, source in reservoir:
    token_counts.append(len(tok.encode(text)))
    samples.append({"text": text[:__PREVIEW_LEN__], "score": score, "source": source})
avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Tokenized {len(token_counts)} reservoir samples, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")
'''

    else:  # first_n
        sampling_code = '''
_t0 = time.time()
_log(f"Step 3/5: Streaming first __COUNT__ rows from first 2 files...")
from datasets import load_dataset
ds = load_dataset("json" if "__FORMAT__" == "jsonl" else "__FORMAT__", data_files=files[:2], split="train", streaming=True)
samples = []
token_counts = []
for i, item in enumerate(ds):
    if i >= __COUNT__:
        break
    text = item.get("__TEXT_FIELD__", "")
    token_counts.append(len(tok.encode(text)))
    samples.append({"text": text[:__PREVIEW_LEN__], "score": str(item.get("score", "")), "source": str(item.get("source", ""))})
    if (i+1) % 200 == 0:
        _log(f"  Sampled {i+1}/__COUNT__ rows...")
avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Sampled {len(token_counts)} rows, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")
'''

    # --- full script template ---
    script = '''import json, os, glob, statistics, subprocess, time, random

def _log(msg):
    print(f"[sample] {msg}", flush=True)

_log("Step 1/5: Scanning __FORMAT__ files...")
_t0 = time.time()
__GLOB_CODE__
_log(f"  Found {len(files)} files, {sum(os.path.getsize(f) for f in files)/(1024**3):.1f}GB ({time.time()-_t0:.1f}s)")

_log("Step 2/5: Loading tokenizer...")
_t0 = time.time()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("__TOKENIZER__", trust_remote_code=True)
_log(f"  Tokenizer ready ({time.time()-_t0:.1f}s)")

__SAMPLING_CODE__

_log("Step 4/5: Estimating total tokens...")
_t0 = time.time()
if "__FORMAT__" == "parquet":
    import pyarrow.parquet as pq, pyarrow.compute as pc
    _first_schema = pq.ParquetFile(files[0]).schema_arrow
    _has_tc = "token_count" in _first_schema.names
    if _has_tc:
        _log(f"  token_count column found, summing across {len(files)} files...")
        total_tokens = 0
        for _idx, _f in enumerate(files):
            _t = pq.read_table(_f, columns=["token_count"])
            total_tokens += int(pc.sum(_t["token_count"]).as_py())
            if (_idx+1) % 50 == 0:
                _log(f"  Summed {_idx+1}/{len(files)} files...")
    else:
        _log(f"  No token_count column, using row_count x avg_tokens across {len(files)} files...")
        total_rows = 0
        for _idx, _f in enumerate(files):
            try:
                total_rows += pq.ParquetFile(_f).metadata.num_rows
            except:
                pass
            if (_idx+1) % 50 == 0:
                _log(f"  Read metadata {_idx+1}/{len(files)} files...")
        total_tokens = int(total_rows * avg)
    _log(f"  Estimation done: {total_tokens/1e9:.2f}B tokens ({time.time()-_t0:.1f}s)")
else:
    wc = subprocess.run(["wc", "-l", files[0]], capture_output=True, text=True)
    lines_per_file = int(wc.stdout.split()[0]) if wc.returncode == 0 else 400000
    total_tokens = int(len(files) * lines_per_file * avg)

_log("Step 5/5: Saving results...")
result = {
    "dataset": "__DS_NAME__",
    "files": len(files),
    "total_size_GB": round(sum(os.path.getsize(f) for f in files)/(1024**3), 1),
    "est_total_tokens_B": round(total_tokens/1e9, 6),
    "sample_count": len(samples),
    "avg_tokens_per_row": round(avg, 1),
    "median_tokens": int(statistics.median(token_counts)) if token_counts else 0,
    "file_list": files,
    "samples": samples,
}

out = "__OUTPUT_PATH__"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

_log(f"Total tokens: {result['est_total_tokens_B']}B")
_log(f"Avg tokens/row: {result['avg_tokens_per_row']}")
_log(f"Result saved: {out}")
_log("DONE")
'''
    return (script
            .replace("__SAMPLING_CODE__", sampling_code)
            .replace("__FORMAT__", ds_cfg['format'])
            .replace("__GLOB_CODE__", glob_code.strip())
            .replace("__TOKENIZER__", rt['tokenizer'])
            .replace("__COUNT__", str(count))
            .replace("__TEXT_FIELD__", ds_cfg['text_field'])
            .replace("__PREVIEW_LEN__", str(preview_len))
            .replace("__DS_NAME__", ds_name)
            .replace("__OUTPUT_PATH__", output_path))

def _print_mix_plan(cfg, sample_results):
    """打印混合方案。"""
    mix = cfg["mix"]
    print(f"\n{'='*60}")
    print(f"混合方案")
    print(f"{'='*60}")
    print(f"目标总量: {mix['target_tokens']/1e9:.0f}B tokens")
    print(f"每个bin: {mix['bin_target_tokens']/1e9:.0f}B tokens (~{mix['bin_target_tokens']*4/(1024**3):.0f}GB)")
    
    for ds_name in cfg["datasets"]:
        ratio = mix["ratio"][ds_name]
        target = int(mix["target_tokens"] * ratio)
        sample = sample_results.get(ds_name, {})
        est = sample.get("est_total_tokens_B", 0)
        sufficient = est >= target / 1e9
        print(f"  {ds_name}: {ratio*100:.0f}% -> {target/1e9:.0f}B tokens "
              f"(可用~{est}B, {'足够' if sufficient else '不足'})")
    
    print(f"节点: {len(cfg['nodes'])}台")
    for n in cfg["nodes"]:
        print(f"  {n['alias']} ({n['host']})")

# ============================================================================
# Shard准备
# ============================================================================

def _docker_parquet_token_counts(cfg, ds_name, all_files, avg_tokens):
    """在Docker容器内(conda ms环境)读取parquet文件的token_count，返回每文件的token数列表。
    宿主机无pyarrow，必须委托给容器内的ms环境运行。"""
    if not all_files:
        return []

    rt = cfg["runtime"]
    container = rt["docker"]

    # 写文件列表到临时JSON
    list_path = f"/tmp/_pq_files_{ds_name}.json"
    with open(list_path, "w") as f:
        json.dump({"files": all_files, "avg_tokens": avg_tokens}, f)

    # 生成脚本（普通三引号字符串，避免f-string嵌套问题）
    script = '''import json, sys, pyarrow.parquet as pq, pyarrow.compute as pc

with open(sys.argv[1]) as f:
    data = json.load(f)
files = data["files"]
avg = data["avg_tokens"]
out_path = sys.argv[2]

result = []
for i, fpath in enumerate(files):
    try:
        t = pq.read_table(fpath, columns=["token_count"])
        ft = int(pc.sum(t["token_count"]).as_py())
    except Exception:
        try:
            ft = int(pq.ParquetFile(fpath).metadata.num_rows * avg)
        except Exception:
            ft = 0
    result.append(ft)
    if (i+1) % 50 == 0:
        print(f"  Read {i+1}/{len(files)} files...", flush=True)

with open(out_path, "w") as f:
    json.dump(result, f)
print(f"DONE: {len(result)} files counted", flush=True)
'''
    script_path = f"/tmp/_pq_count_{ds_name}.py"
    with open(script_path, "w") as f:
        f.write(script)

    # 复制脚本和文件列表到容器
    subprocess.run(["docker", "cp", script_path, f"{container}:/tmp/_pq_count.py"])
    subprocess.run(["docker", "cp", list_path, f"{container}:/tmp/_pq_files.json"])

    # 在容器内运行（conda ms环境有pyarrow 21.0.0），stream=True实时显示进度
    print(f"  在Docker容器内读取parquet元数据（{len(all_files)}文件）...")
    docker_exec(
        container,
        "python3 -u /tmp/_pq_count.py /tmp/_pq_files.json /tmp/_pq_result.json",
        workdir=rt["mindspeed_dir"],
        stream=True,
    )

    # 从容器复制结果文件到宿主机
    result_host_path = f"/tmp/_pq_result_{ds_name}.json"
    subprocess.run(["docker", "cp", f"{container}:/tmp/_pq_result.json", result_host_path])

    file_tokens = []
    if os.path.exists(result_host_path):
        try:
            with open(result_host_path) as f:
                file_tokens = json.load(f)
        except Exception:
            pass

    if not file_tokens or len(file_tokens) != len(all_files):
        print(f"  [WARN] Docker内pyarrow读取失败，用文件大小估算")
        total_size = sum(os.path.getsize(f) for f in all_files) if all_files else 1
        est_total = avg_tokens * len(all_files)
        file_tokens = [int(os.path.getsize(f) / total_size * est_total) for f in all_files] if total_size > 0 else [0] * len(all_files)

    return file_tokens

def prepare_shards(cfg, sample_results):
    """根据采样结果创建shard软链接目录。"""
    rt = cfg["runtime"]
    mix = cfg["mix"]
    cache_dir = rt["cache_dir"]
    shard_info = {}  # {ds_name: [{name, files, node}]}
    
    for ds_name, ds_cfg in cfg["datasets"].items():
        ratio = mix["ratio"][ds_name]
        target_tokens = int(mix["target_tokens"] * ratio)
        bin_target = mix["bin_target_tokens"]
        
        sample = sample_results.get(ds_name, {})
        all_files = sample.get("file_list", [])
        avg_tokens = sample.get("avg_tokens_per_row", 1)
        
        # 计算需要多少文件达到目标tokens
        if ds_cfg["format"] == "parquet":
            # parquet有精确行数，用token_count字段
            # 宿主机无pyarrow，委托给Docker容器内的conda ms环境
            file_tokens = _docker_parquet_token_counts(cfg, ds_name, all_files, avg_tokens)
        else:
            # jsonl: 用文件大小比例估算
            total_size = sum(os.path.getsize(f) for f in all_files)
            file_tokens = [int(os.path.getsize(f) / total_size * sample.get("est_total_tokens_B", 0) * 1e9) for f in all_files]
        
        # 选择文件直到达到目标tokens
        selected = []
        acc = 0
        for f, ft in zip(all_files, file_tokens):
            if acc >= target_tokens:
                break
            selected.append(f)
            acc += ft
        
        # 按bin_target分shard
        shards = []
        current = []
        current_tokens = 0
        for f, ft in zip(selected, file_tokens[:len(selected)]):
            if current_tokens + ft > bin_target and current:
                shards.append(current)
                current = [f]
                current_tokens = ft
            else:
                current.append(f)
                current_tokens += ft
        if current:
            shards.append(current)
        
        # 分配节点
        nodes = cfg["nodes"]
        for i, shard_files in enumerate(shards):
            node = nodes[i % len(nodes)]
            shards[i] = {
                "name": f"shard_{i:03d}",
                "files": shard_files,
                "node": node,
                "est_tokens": sum(file_tokens[:len(selected)][sum(len(s) for s in shards[:i]):sum(len(s) for s in shards[:i+1])]),
            }
        
        shard_info[ds_name] = shards
        print(f"  {ds_name}: {len(selected)}文件 -> {len(shards)}个shard")
    
    # 在每个节点创建symlink目录
    _create_symlinks(cfg, shard_info)
    
    # 写配置文件
    _write_configs(cfg, shard_info, sample_results)
    
    return shard_info

def _create_symlinks(cfg, shard_info):
    """在各节点上创建shard软链接。"""
    rt = cfg["runtime"]
    cache_dir = rt["cache_dir"]
    
    for node in cfg["nodes"]:
        host = node["host"]
        tasks = []
        for ds_name, shards in shard_info.items():
            ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
            for shard in shards:
                if shard["node"]["host"] == host:
                    tasks.append((ds_name, ds_out, shard))
        
        if not tasks:
            continue
        
        # 生成创建symlink的Python脚本
        script = "import os, glob\n"
        for ds_name, ds_out, shard in tasks:
            shard_dir = f"{cache_dir}/shard_links/{ds_out}/{shard['name']}"
            script += f"os.makedirs('{shard_dir}', exist_ok=True)\n"
            script += f"for old in glob.glob(os.path.join('{shard_dir}', '*')): os.remove(old)\n"
            for f in shard["files"]:
                parent = os.path.basename(os.path.dirname(f))
                link_name = f"{parent}_{os.path.basename(f)}" if parent else os.path.basename(f)
                script += f"os.symlink('{f}', os.path.join('{shard_dir}', '{link_name}'))\n"
            script += f"print(f\"  {ds_out}/{shard['name']}: {{len(glob.glob(os.path.join('{shard_dir}', '*')))}} files\")\n"
        
        script_path = "/tmp/prep_shards.py"
        with open(script_path, "w") as f:
            f.write(script)
        
        if host == "localhost" or host in _local_ips():
            subprocess.run(["docker", "cp", script_path, f"{rt['docker']}:/tmp/prep_shards.py"])
            r = docker_exec(rt["docker"], "python3 /tmp/prep_shards.py", workdir=rt["mindspeed_dir"])
        else:
            # SSH到远程节点，在Docker内创建symlinks
            subprocess.run(["scp", "-o", "StrictHostKeyChecking=no", script_path, f"{node['user']}@{host}:/tmp/prep_shards.py"])
            subprocess.run(["scp", "-o", "StrictHostKeyChecking=no", script_path, f"{node['user']}@{host}:/tmp/prep_shards_local.py"])
            # 先把脚本拷进容器
            ssh_run(host, node["user"], f"docker cp /tmp/prep_shards.py {rt['docker']}:/tmp/prep_shards.py")
            r = docker_exec(rt["docker"], "python3 /tmp/prep_shards.py", workdir=rt["mindspeed_dir"], host=host, user=node["user"])
        
        print(r.stdout.strip() if r.stdout else f"  {node['alias']}: shard_links created")

def _local_ips():
    """获取本机所有IP。"""
    try:
        r = subprocess.run(["hostname", "-I"], capture_output=True, text=True)
        return r.stdout.strip().split()
    except:
        return []

def _local_ip():
    """获取本机第一个IP（向后兼容）。"""
    ips = _local_ips()
    return ips[0] if ips else ""

def _write_configs(cfg, shard_info, sample_results):
    """写mix_config.json和manifest。"""
    rt = cfg["runtime"]
    out_base = cfg["output"]["base_dir"]
    os.makedirs(out_base, exist_ok=True)
    
    manifest = {
        "name": "混合预训练数据",
        "created_at": datetime.now().isoformat(),
        "tokenizer": rt["tokenizer"],
        "target_total_tokens_B": cfg["mix"]["target_tokens"] / 1e9,
        "datasets": {},
    }
    
    for ds_name, shards in shard_info.items():
        ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
        out_dir = os.path.join(out_base, ds_out)
        os.makedirs(out_dir, exist_ok=True)
        
        config = {
            "dataset": ds_name,
            "ratio": cfg["mix"]["ratio"][ds_name],
            "target_tokens_B": cfg["mix"]["target_tokens"] * cfg["mix"]["ratio"][ds_name] / 1e9,
            "source": cfg["datasets"][ds_name]["input"],
            "output_dir": out_dir,
            "tokenizer": rt["tokenizer"],
            "n_subs": cfg["parallel"]["n_subs"],
            "workers": cfg["parallel"]["workers"],
            "shards": [{"name": s["name"], "files": s["files"], "node": s["node"]["alias"]} for s in shards],
        }
        with open(os.path.join(out_dir, "mix_config.json"), "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        manifest["datasets"][ds_name] = {
            "ratio": cfg["mix"]["ratio"][ds_name],
            "output_dir": out_dir,
            "shard_count": len(shards),
        }
    
    # 保存sample_result到NFS（按配置名区分,供--resume读取）
    config_name = cfg.get("_config_name", "default")
    sample_path = os.path.join(out_base, f"sample_result_{config_name}.json")
    with open(sample_path, "w") as f:
        json.dump(sample_results, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(out_base, "mix_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    
    print(f"配置文件已写入: {out_base}")

# ============================================================================
# 转换执行
# ============================================================================

def _get_disk_avail(path, host="localhost", user="root"):
    """获取路径所在磁盘的可用空间（如'2.0T'）。
    如果path不存在（如cache_dir尚未创建），逐级回退到父目录。"""
    # 逐级回退：path不存在时尝试父目录，直到/或path不变
    check_path = path
    fallback_paths = []
    while True:
        fallback_paths.append(check_path)
        parent = os.path.dirname(check_path)
        if parent == check_path or parent == "/":
            break
        check_path = parent

    for cp in fallback_paths:
        if host == "localhost" or host in _local_ips():
            r = subprocess.run(["df", "-h", cp], capture_output=True, text=True, timeout=10)
        else:
            r = subprocess.run(["ssh", "-o", "ConnectTimeout=5", f"{user}@{host}", f"df -h {cp}"],
                               capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            lines = r.stdout.strip().split("\n")
            if len(lines) >= 2:
                parts = lines[-1].split()
                if len(parts) >= 4:
                    return parts[3]  # Avail列
    return "未知"

def _parse_size_to_gb(size_str):
    """将df输出的尺寸字符串(如'2.0T','500G')转为GB数字。"""
    s = size_str.strip().upper()
    if not s or s == "未知":
        return 0
    try:
        if s.endswith("T"):
            return float(s[:-1]) * 1024
        if s.endswith("G"):
            return float(s[:-1])
        if s.endswith("M"):
            return float(s[:-1]) / 1024
        if s.endswith("K"):
            return float(s[:-1]) / (1024 * 1024)
        return float(s) / (1024**3)
    except ValueError:
        return 0

def _shard_is_completed(out_dir, shard_name, text_field):
    """检查某个shard的bin/idx文件是否都存在且非空。"""
    prefix = os.path.join(out_dir, shard_name)
    bin_file = f"{prefix}_{text_field}_document.bin"
    idx_file = f"{prefix}_{text_field}_document.idx"
    return (os.path.exists(bin_file) and os.path.getsize(bin_file) > 0 and
            os.path.exists(idx_file) and os.path.getsize(idx_file) > 0)

def _filter_completed_shards(cfg, shard_info):
    """过滤掉已完成的shard(bin/idx都存在且非空)。
    返回 (filtered_shard_info, skipped_count, skipped_detail)。"""
    out_base = cfg["output"]["base_dir"]
    filtered = {}
    skipped_count = 0
    skipped_detail = []  # [(ds_name, shard_name)]

    for ds_name, shards in shard_info.items():
        ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
        text_field = cfg["datasets"][ds_name]["text_field"]
        out_dir = os.path.join(out_base, ds_out)

        remaining = []
        for shard in shards:
            if _shard_is_completed(out_dir, shard["name"], text_field):
                skipped_count += 1
                skipped_detail.append((ds_out, shard["name"]))
            else:
                remaining.append(shard)

        if remaining:
            filtered[ds_name] = remaining

    return filtered, skipped_count, skipped_detail

def _print_conversion_plan(cfg, shard_info):
    """转换前显示各节点方案、磁盘空间、预计时间，等待用户确认。"""
    rt = cfg["runtime"]
    out_base = cfg["output"]["base_dir"]
    cache_dir = rt["cache_dir"]

    # 按节点分组
    node_tasks = {}
    for ds_name, shards in shard_info.items():
        ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
        for shard in shards:
            host = shard["node"]["host"]
            node_tasks.setdefault(host, []).append((ds_out, shard))

    print(f"\n{'='*60}")
    print("转换方案")
    print(f"{'='*60}")
    print(f"  并行模式: {len(node_tasks)}个节点同时转换")

    total_output_gb = 0
    warnings = []

    for host, tasks in node_tasks.items():
        node = next(n for n in cfg["nodes"] if n["host"] == host)

        node_tokens = sum(s["est_tokens"] for _, s in tasks)
        node_bin_gb = node_tokens * 4 / (1024**3)
        node_input_gb = sum(os.path.getsize(f) for _, s in tasks for f in s["files"]) / (1024**3)
        node_cache_gb = node_input_gb * 2
        total_output_gb += node_bin_gb

        cache_avail = _get_disk_avail(cache_dir, host, node["user"])
        output_avail = _get_disk_avail(out_base, host, node["user"])
        cache_avail_gb = _parse_size_to_gb(cache_avail)
        output_avail_gb = _parse_size_to_gb(output_avail)

        cache_ok = cache_avail_gb > node_cache_gb
        output_ok = output_avail_gb > node_bin_gb
        if not cache_ok:
            warnings.append(f"{node['alias']} 缓存空间不足: 需要{node_cache_gb:.0f}GB, 可用{cache_avail}")
        if not output_ok:
            warnings.append(f"{node['alias']} 输出空间不足: 需要{node_bin_gb:.0f}GB, 可用{output_avail}")

        # 估算时间 (约1分钟/1B tokens, 基于之前n-subs=128的实测)
        est_minutes = max(1, node_tokens / 1e9 * 1.0)

        print(f"\n  {node['alias']} ({host}):")
        print(f"    分配: {len(tasks)}个shard")
        for ds_out, shard in tasks:
            shard_gb = shard["est_tokens"] * 4 / (1024**3)
            print(f"      {shard['name']}: {len(shard['files'])}文件, ~{shard['est_tokens']/1e9:.1f}B tokens, ~{shard_gb:.0f}GB")
        print(f"    合计: ~{node_tokens/1e9:.1f}B tokens, 输出~{node_bin_gb:.0f}GB")
        print(f"    缓存: 需要~{node_cache_gb:.0f}GB(临时), 可用{cache_avail} [{cache_dir}]")
        print(f"    输出: 需要~{node_bin_gb:.0f}GB, 可用{output_avail} [{out_base}]")
        print(f"    预计耗时: ~{est_minutes:.0f}分钟")

    print(f"\n  总输出: ~{total_output_gb:.0f}GB ({out_base})")

    if warnings:
        print(f"\n  ⚠ 警告:")
        for w in warnings:
            print(f"    - {w}")

    ans = input("\n确认开始转换? [y/N]: ")
    if ans.lower() != "y":
        print("用户取消。")
        sys.exit(0)

def launch_conversion(cfg, shard_info):
    """在所有节点上并行启动转换。"""
    rt = cfg["runtime"]
    n_subs = _resolve_n_subs(cfg)
    workers = cfg["parallel"]["workers"]
    log_dir = rt["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    
    # 按节点分组shard
    node_tasks = {}  # {host: [(ds_out, shard)]}
    for ds_name, shards in shard_info.items():
        ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
        for shard in shards:
            host = shard["node"]["host"]
            node_tasks.setdefault(host, []).append((ds_out, shard))
    
    total_start = time.time()
    
    # 为所有节点生成脚本并同时启动（真并行）
    node_procs = []  # [[node, popen, output_lines, script_path]]
    
    for host, tasks in node_tasks.items():
        node = next(n for n in cfg["nodes"] if n["host"] == host)
        script = _gen_node_script(cfg, tasks, n_subs, workers)
        script_path = os.path.join(log_dir, f"run_{node['alias']}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        os.chmod(script_path, 0o755)
        
        print(f"启动 {node['alias']} ({host}): {len(tasks)}个shard...")
        
        if host == "localhost" or host in _local_ips():
            p = subprocess.Popen(
                ["bash", script_path],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
        else:
            # SCP脚本到远程节点并执行
            remote_path = f"/tmp/run_{node['alias']}.sh"
            subprocess.run(["scp", "-o", "StrictHostKeyChecking=no", script_path, f"{node['user']}@{host}:{remote_path}"], timeout=30)
            p = subprocess.Popen(
                ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no", f"{node['user']}@{host}", f"bash {remote_path}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
        
        node_procs.append([node, p, [], script_path])
    
    # 用线程同时读取所有节点的实时输出
    def _read_node_output(np):
        node, p, output_lines, _ = np
        prefix = f"[{node['alias']}]"
        for line in p.stdout:
            line_str = line.rstrip("\n")
            # 过滤tqdm进度条(含\r的行),减少run.py主机的CPU开销
            # 重要消息(echo/ERROR/INFO/完成等)不含\r,不受影响
            if '\r' in line_str:
                continue
            if line_str.strip():
                print(f"{prefix} {line_str}", flush=True)
            output_lines.append(line_str)
    
    threads = []
    for np in node_procs:
        t = threading.Thread(target=_read_node_output, args=(np,))
        t.start()
        threads.append(t)
    
    for t in threads:
        t.join()
    
    # 收集结果
    procs = []
    for node, p, output_lines, script_path in node_procs:
        p.wait()
        procs.append((node, subprocess.CompletedProcess(
            args=script_path, returncode=p.returncode,
            stdout="\n".join(output_lines)
        )))
    
    total_time = time.time() - total_start
    
    # 汇报结果
    print(f"\n{'='*60}")
    print(f"转换完成! 耗时: {total_time:.0f}秒 ({total_time/60:.1f}分钟)")
    print(f"{'='*60}")
    for node, p in procs:
        status = "成功" if p.returncode == 0 else "失败"
        print(f"  {node['alias']} ({node['host']}): {status}")
        if p.stdout:
            for line in p.stdout.strip().split("\n")[-3:]:
                print(f"    {line}")
    
    return total_time

def _resolve_n_subs(cfg):
    """解析n_subs参数。"""
    n = cfg["parallel"]["n_subs"]
    if n == "auto":
        return max(1, min(128, (os.cpu_count() or 4) // 2))
    return int(n)

def _gen_node_script(cfg, tasks, n_subs, workers):
    """生成节点转换脚本（bash，在节点上直接运行）。"""
    rt = cfg["runtime"]
    out_base = cfg["output"]["base_dir"]
    cache_dir = rt["cache_dir"]
    log_dir = rt["log_dir"]
    container = rt["docker"]
    ms_dir = rt["mindspeed_dir"]
    tokenizer = rt["tokenizer"]
    append_eod = "--append-eod" if rt.get("append_eod", True) else ""
    log_interval = 10000
    
    lines = [
        "#!/bin/bash",
        "set -uo pipefail",  # 不用-e，让单个shard失败不影响其他
        f"export HOME=/mnt/models",
        f"export HF_HOME=/mnt/models/huggingface_cache",
        f"export HF_DATASETS_CACHE=/mnt/models/huggingface_cache",
        f"export HF_HUB_OFFLINE=1",
        f"export TRANSFORMERS_OFFLINE=1",
        f"export XDG_CACHE_HOME=/mnt/models/.cache",
        f"export TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        f"mkdir -p {cache_dir} {log_dir}",
        "",
    ]
    
    for ds_out, shard in tasks:
        ds_name = next(k for k, v in cfg['output']['subdir'].items() if v == ds_out)
        text_field = cfg['datasets'][ds_name]['text_field']
        out_dir = os.path.join(out_base, ds_out)
        out_prefix = os.path.join(out_dir, shard["name"])
        bin_file = f"{out_prefix}_{text_field}_document.bin"
        idx_file = f"{out_prefix}_{text_field}_document.idx"
        shard_dir = f"{cache_dir}/shard_links/{ds_out}/{shard['name']}"
        
        # 跳过已完成
        lines.append(f'# {ds_out}/{shard["name"]}')
        # 清理上次中断残留的子分片中间文件(N_of_128_*)
        lines.append(f'rm -f {out_dir}/*_of_128_{shard["name"]}_* 2>/dev/null || true')
        lines.append(f'if [ -f "{bin_file}" ] && [ -s "{bin_file}" ] && [ -f "{idx_file}" ] && [ -s "{idx_file}" ]; then')
        lines.append(f'    echo "[{shard["name"]}] {ds_out} 已存在，跳过"')
        lines.append(f'else')
        lines.append(f'    echo "[{shard["name"]}] {ds_out} 开始..."')
        lines.append(f'    T0=$(date +%s)')
        
        # Docker exec调用preprocess_data.py
        docker_cmd = (
            f"docker exec -w {ms_dir} {container} bash -c '"
            f"source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && "
            f"export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:"
            f"/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH && "
            f"source /root/miniconda3/etc/profile.d/conda.sh && "
            f"conda activate ms && "
            f"export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && "
            f"export HOME=/mnt/models && "
            f"export HF_HOME=/mnt/models/huggingface_cache && "
            f"export HF_DATASETS_CACHE=/mnt/models/huggingface_cache && "
            f"export HF_HUB_OFFLINE=1 && "
            f"export TRANSFORMERS_OFFLINE=1 && "
            f"export XDG_CACHE_HOME=/mnt/models/.cache && "
            f"export TMPDIR={cache_dir} && "
            f"PYTHONUNBUFFERED=1 python3 -u ./preprocess_data.py "
            f"--input {shard_dir} "
            f"--tokenizer-name-or-path {tokenizer} "
            f"--tokenizer-type PretrainedFromHF "
            f"--handler-name GeneralPretrainHandler "
            f"--output-prefix {out_prefix} "
            f"--json-keys {text_field} "
            f"--cache-dir {cache_dir} "
            f"{append_eod} "
            f"--workers {workers} "
            f"--n-subs {n_subs} "
            f"--log-interval {log_interval}"
            f"'"
        )
        lines.append(f'    {docker_cmd} 2>&1 | tee {log_dir}/{shard["name"]}.log')
        lines.append(f'    T1=$(date +%s)')
        lines.append(f'    echo "[{shard["name"]}] {ds_out} 完成 ($((T1-T0))秒)"')
        # 转换完成后清理子分片中间文件(preprocess_data.py通常会自动清理,这里兜底)
        lines.append(f'    rm -f {out_dir}/*_of_128_{shard["name"]}_* 2>/dev/null || true')
        lines.append(f'fi')
        lines.append("")
        
        # 缓存清理(关键: 必须清理parquet/子目录,否则HF Arrow缓存累积~96GB/shard)
        lines.append(f'rm -rf {cache_dir}/parquet 2>/dev/null || true')
        lines.append(f'rm -f {cache_dir}/*.arrow {cache_dir}/*.lock 2>/dev/null || true')
        lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.arrow" -delete 2>/dev/null || true')
        lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.lock" -delete 2>/dev/null || true')
        lines.append("")

    # 所有shard完成后清理临时缓存(HF Arrow缓存、symlinks、torchinductor等)
    lines.append(f'# 清理临时缓存')
    lines.append(f'rm -rf {cache_dir}/* 2>/dev/null || true')
    lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.arrow" -delete 2>/dev/null || true')
    lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.lock" -delete 2>/dev/null || true')
    lines.append(f'echo "[cleanup] 已清理临时缓存: {cache_dir}"')
    lines.append(f'echo "NODE_DONE"')
    return "\n".join(lines)

# ============================================================================
# 验证
# ============================================================================

def verify_and_summarize(cfg):
    """验证输出文件，更新manifest。"""
    out_base = cfg["output"]["base_dir"]
    manifest_path = os.path.join(out_base, "mix_manifest.json")
    
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    total_bytes = 0
    total_tokens = 0
    
    for ds_name in cfg["datasets"]:
        ds_out = cfg["output"]["subdir"].get(ds_name, ds_name)
        out_dir = os.path.join(out_base, ds_out)
        text_field = cfg['datasets'][ds_name]['text_field']
        
        bins = sorted(glob.glob(os.path.join(out_dir, f"shard_*_{text_field}_document.bin")))
        ds_bytes = sum(os.path.getsize(b) for b in bins)
        ds_tokens = ds_bytes // 4
        
        # Ensure dataset entry exists in manifest (may be missing if manifest
        # was written by a previous run of a different config sharing the same
        # output base_dir, or if _write_configs didn't run / was overwritten)
        if ds_name not in manifest.get("datasets", {}):
            manifest.setdefault("datasets", {})[ds_name] = {
                "output_dir": out_dir,
                "shard_count": len(bins),
            }
        
        manifest["datasets"][ds_name]["actual_tokens_B"] = round(ds_tokens / 1e9, 2)
        manifest["datasets"][ds_name]["actual_size_GB"] = round(ds_bytes / (1024**3), 1)
        manifest["datasets"][ds_name]["shard_count"] = len(bins)
        
        total_bytes += ds_bytes
        total_tokens += ds_tokens
        
        print(f"  {ds_name}: {ds_bytes/(1024**3):.1f}GB, {ds_tokens/1e9:.2f}B tokens ({len(bins)} shards)")
    
    manifest["actual_total_tokens_B"] = round(total_tokens / 1e9, 2)
    manifest["actual_total_size_GB"] = round(total_bytes / (1024**3), 1)
    
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    
    print(f"\n总计: {total_bytes/(1024**3):.1f}GB, {total_tokens/1e9:.2f}B tokens")
    print(f"Manifest: {manifest_path}")

# ============================================================================
# 主流程
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="数据转换工具")
    parser.add_argument("config", help="YAML配置文件路径")
    parser.add_argument("--sample-only", action="store_true", help="仅采样不转换")
    parser.add_argument("--skip-sample", action="store_true", help="跳过采样直接转换")
    parser.add_argument("--resume", action="store_true", help="增量续转(等同于--skip-sample)")
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    rt = cfg["runtime"]
    cfg["_config_name"] = os.path.splitext(os.path.basename(args.config))[0]
    
    print(f"{'='*60}")
    print(f"数据转换: {args.config}")
    print(f"{'='*60}")
    
    # 检查节点前置条件
    print(f"\n{'='*60}")
    print("节点前置条件检查")
    print(f"{'='*60}")
    all_nodes_ok = True
    for node in cfg["nodes"]:
        ok, checks = check_node_prerequisites(node, rt, cfg["output"]["base_dir"])
        mark = "✓" if ok else "✗"
        print(f"\n  {mark} {node['alias']} ({node['host']}):")
        for check_name, check_ok, detail in checks:
            m = "✓" if check_ok else "✗"
            print(f"      {m} {check_name}: {detail}")
        if not ok:
            all_nodes_ok = False

    if not all_nodes_ok:
        print(f"\n  ⚠ 部分节点前置条件不满足，请修复后重试。")
        sys.exit(1)
    print(f"\n  所有节点前置条件满足。")
    
    os.makedirs(rt["log_dir"], exist_ok=True)
    os.makedirs(rt["cache_dir"], exist_ok=True)
    
    # 采样
    if not args.skip_sample and not args.resume:
        sample_results = run_sampling(cfg)
    else:
        # 从NFS读取之前的采样结果(按配置名区分,避免不同配置互相干扰)
        config_name = cfg.get("_config_name", "default")
        sample_path = os.path.join(cfg["output"]["base_dir"], f"sample_result_{config_name}.json")
        if os.path.exists(sample_path):
            with open(sample_path) as f:
                sample_results = json.load(f)
            print(f"使用已有采样结果: {sample_path}")
        else:
            print("[WARN] 未找到采样结果，将直接扫描全部文件")
            sample_results = {}
    
    if args.sample_only:
        return
    
    # 准备shard
    print(f"\n{'='*60}")
    print("准备shard目录")
    print(f"{'='*60}")
    shard_info = prepare_shards(cfg, sample_results)

    # --resume/--skip-sample: 过滤已完成的shard,只显示剩余
    if args.resume or args.skip_sample:
        shard_info, skipped, skipped_detail = _filter_completed_shards(cfg, shard_info)
        if skipped > 0:
            print(f"\n  已完成 {skipped} 个shard,跳过:")
            for ds_out, sname in skipped_detail:
                print(f"    ✓ {ds_out}/{sname}")
        total_remaining = sum(len(shards) for shards in shard_info.values())
        if total_remaining == 0:
            print(f"\n  所有shard已完成,无需转换。")
            verify_and_summarize(cfg)
            return
        print(f"  剩余 {total_remaining} 个shard待转换。")

    # 转换方案确认
    _print_conversion_plan(cfg, shard_info)

    # 转换
    print(f"\n{'='*60}")
    print("启动转换")
    print(f"{'='*60}")
    launch_conversion(cfg, shard_info)
    
    # 验证
    print(f"\n{'='*60}")
    print("验证和统计")
    print(f"{'='*60}")
    verify_and_summarize(cfg)

if __name__ == "__main__":
    main()