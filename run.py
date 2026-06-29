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
    cfg.setdefault("sampling", {"count": 1000, "wait_confirm": True})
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
        script = _gen_sample_script(ds_name, ds_cfg, rt, cfg["sampling"]["count"])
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
        result_path = os.path.join(rt["log_dir"], f"sample_{ds_name}.json")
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

def _gen_sample_script(ds_name, ds_cfg, rt, count):
    """生成采样Python脚本。用普通字符串+replace避免f-string转义地狱。"""
    subdirs = ds_cfg.get("subdirs", [])
    if subdirs:
        glob_code = "subdirs = %r\n" % subdirs
        glob_code += "files = []\n"
        glob_code += "for sd in subdirs:\n"
        glob_code += "    files.extend(sorted(glob.glob(os.path.join(%r, sd, '*.%s'))))\n" % (ds_cfg['input'], ds_cfg['format'])
    else:
        glob_code = "files = sorted(glob.glob(os.path.join(%r, '**', '*.%s'), recursive=True))\n" % (ds_cfg['input'], ds_cfg['format'])

    # 用普通字符串模板+占位符替换，彻底避免 {{ }} 转义问题
    script = '''import json, os, glob, statistics, subprocess, time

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

_log("Step 3/5: Streaming __COUNT__ rows for tokenization...")
_t0 = time.time()
from datasets import load_dataset
ds = load_dataset("__FORMAT__", data_files=files[:2], split="train", streaming=True)

samples = []
token_counts = []
for i, item in enumerate(ds):
    if i >= __COUNT__:
        break
    text = item.get("__TEXT_FIELD__", "")
    token_counts.append(len(tok.encode(text)))
    samples.append({"text": text[:300]})
    if (i+1) % 100 == 0:
        _log(f"  Tokenized {i+1}/__COUNT__ rows...")

avg = statistics.mean(token_counts) if token_counts else 0
_log(f"  Sampled {len(token_counts)} rows, avg {avg:.0f} tokens/row ({time.time()-_t0:.1f}s)")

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
    "est_total_tokens_B": round(total_tokens/1e9, 2),
    "sample_count": len(samples),
    "avg_tokens_per_row": round(avg, 1),
    "median_tokens": int(statistics.median(token_counts)) if token_counts else 0,
    "file_list": files,
    "samples": samples,
}

out = "__LOG_DIR__/sample___DS_NAME__.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

_log(f"Total tokens: {result['est_total_tokens_B']}B")
_log(f"Avg tokens/row: {result['avg_tokens_per_row']}")
_log(f"Result saved: {out}")
_log("DONE")
'''
    return (script
            .replace("__FORMAT__", ds_cfg['format'])
            .replace("__GLOB_CODE__", glob_code.strip())
            .replace("__TOKENIZER__", rt['tokenizer'])
            .replace("__COUNT__", str(count))
            .replace("__TEXT_FIELD__", ds_cfg['text_field'])
            .replace("__DS_NAME__", ds_name)
            .replace("__LOG_DIR__", rt['log_dir']))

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
            import pyarrow.parquet as pq, pyarrow.compute as pc
            file_tokens = []
            for f in all_files:
                try:
                    t = pq.read_table(f, columns=["token_count"])
                    ft = int(pc.sum(t["token_count"]).as_py())
                except:
                    ft = int(pq.ParquetFile(f).metadata.num_rows * avg_tokens)
                file_tokens.append(ft)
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
        
        if host == "localhost" or host == _local_ip():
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

def _local_ip():
    """获取本机IP。"""
    try:
        r = subprocess.run(["hostname", "-I"], capture_output=True, text=True)
        return r.stdout.strip().split()[0]
    except:
        return ""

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
    
    # 保存sample_result到NFS（供远程节点读取）
    sample_path = os.path.join(out_base, "sample_result.json")
    with open(sample_path, "w") as f:
        json.dump(sample_results, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(out_base, "mix_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    
    print(f"配置文件已写入: {out_base}")

# ============================================================================
# 转换执行
# ============================================================================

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
    procs = []
    
    for host, tasks in node_tasks.items():
        node = next(n for n in cfg["nodes"] if n["host"] == host)
        # 生成该节点的转换脚本
        script = _gen_node_script(cfg, tasks, n_subs, workers)
        script_path = os.path.join(log_dir, f"run_{node['alias']}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        os.chmod(script_path, 0o755)
        
        print(f"启动 {node['alias']} ({host}): {len(tasks)}个shard...")
        
        if host == "localhost" or host == _local_ip():
            p = subprocess.run(["bash", script_path], capture_output=True, text=True, timeout=7200)
            procs.append((node, p))
        else:
            # SCP脚本到远程节点并执行
            remote_path = f"/tmp/run_{node['alias']}.sh"
            subprocess.run(["scp", "-o", "StrictHostKeyChecking=no", script_path, f"{node['user']}@{host}:{remote_path}"], timeout=30)
            p = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no", f"{node['user']}@{host}", f"bash {remote_path}"],
                capture_output=True, text=True, timeout=7200
            )
            procs.append((node, p))
    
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
        f"export XDG_CACHE_HOME=/mnt/models/.cache",
        f"export TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        f"mkdir -p {cache_dir} {log_dir}",
        "",
    ]
    
    for ds_out, shard in tasks:
        out_dir = os.path.join(out_base, ds_out)
        out_prefix = os.path.join(out_dir, shard["name"])
        bin_file = f"{out_prefix}_text_document.bin"
        idx_file = f"{out_prefix}_text_document.idx"
        shard_dir = f"{cache_dir}/shard_links/{ds_out}/{shard['name']}"
        
        # 跳过已完成
        lines.append(f'# {ds_out}/{shard["name"]}')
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
            f"export XDG_CACHE_HOME=/mnt/models/.cache && "
            f"export TMPDIR={cache_dir} && "
            f"python3 ./preprocess_data.py "
            f"--input {shard_dir} "
            f"--tokenizer-name-or-path {tokenizer} "
            f"--tokenizer-type PretrainedFromHF "
            f"--handler-name GeneralPretrainHandler "
            f"--output-prefix {out_prefix} "
            f"--json-keys {cfg['datasets'][next(k for k,v in cfg['output']['subdir'].items() if v==ds_out)]['text_field']} "
            f"--cache-dir {cache_dir} "
            f"{append_eod} "
            f"--workers {workers} "
            f"--n-subs {n_subs} "
            f"--log-interval {log_interval}"
            f"'"
        )
        lines.append(f'    {docker_cmd} >> {log_dir}/{shard["name"]}.log 2>&1')
        lines.append(f'    T1=$(date +%s)')
        lines.append(f'    echo "[{shard["name"]}] {ds_out} 完成 ($((T1-T0))秒)"')
        lines.append(f'fi')
        lines.append("")
        
        # 缓存清理
        lines.append(f'rm -rf {cache_dir}/*.arrow {cache_dir}/*.lock 2>/dev/null || true')
        lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.arrow" -delete 2>/dev/null || true')
        lines.append(f'find /mnt/models/huggingface_cache/datasets -name "*.lock" -delete 2>/dev/null || true')
        lines.append("")
    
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
        
        bins = sorted(glob.glob(os.path.join(out_dir, "shard_*_text_document.bin")))
        ds_bytes = sum(os.path.getsize(b) for b in bins)
        ds_tokens = ds_bytes // 4
        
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
    
    print(f"{'='*60}")
    print(f"数据转换: {args.config}")
    print(f"{'='*60}")
    
    # 检查节点
    for node in cfg["nodes"]:
        ok, msg = check_node(node["host"], node["user"], rt["docker"])
        print(f"  {node['alias']} ({node['host']}): {msg}")
    
    os.makedirs(rt["log_dir"], exist_ok=True)
    os.makedirs(rt["cache_dir"], exist_ok=True)
    
    # 采样
    if not args.skip_sample and not args.resume:
        sample_results = run_sampling(cfg)
    else:
        # 从NFS读取之前的采样结果
        sample_path = os.path.join(cfg["output"]["base_dir"], "sample_result.json")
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
