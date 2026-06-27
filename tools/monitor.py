#!/usr/bin/env python3
"""
转换进度监控看板 - 在主机终端运行
实时展示两节点转换进度、系统资源、磁盘空间

用法:
    python3 /mnt/models/CODE/data-convert/scripts/monitor.py
    python3 /mnt/models/CODE/data-convert/scripts/monitor.py --no-ssh  # 不检查远程节点
"""
import os
import sys
import time
import json
import subprocess
import threading
from pathlib import Path

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.layout import Layout
    from rich.text import Text
    from rich.live import Live
    from rich import box
    RICH = True
except ImportError:
    RICH = False

# ==================== 配置 ====================
OUTPUT_BASE = "/mnt/models/DATA_BIN/CPM"
FW_OUTPUT = os.path.join(OUTPUT_BASE, "fineweb-edu-10BT")
CCI_OUTPUT = os.path.join(OUTPUT_BASE, "cci4-zh-cc-10BT")
LOG_BASE = "/mnt/data1/logs/mix-20bt"
CACHE_DIR = "/mnt/data1/tmp-mix-20bt"
NODE0 = "110.129.0.16"
NODE1 = "110.129.0.7"
NODE1_USER = "root"

SHARDS = [
    ("fineweb-edu/shard_000", FW_OUTPUT, "shard_000", NODE0),
    ("fineweb-edu/shard_001", FW_OUTPUT, "shard_001", NODE1),
    ("cci4-zh-cc/shard_000", CCI_OUTPUT, "shard_000", NODE0),
    ("cci4-zh-cc/shard_001", CCI_OUTPUT, "shard_001", NODE1),
]


def get_bin_info(output_dir, shard_name):
    """检查shard的bin/idx文件状态"""
    bin_file = os.path.join(output_dir, f"{shard_name}_text_document.bin")
    idx_file = os.path.join(output_dir, f"{shard_name}_text_document.idx")
    bin_exists = os.path.exists(bin_file) and os.path.getsize(bin_file) > 0
    idx_exists = os.path.exists(idx_file) and os.path.getsize(idx_file) > 0
    if bin_exists:
        size = os.path.getsize(bin_file)
        tokens = size / 4
        return {"status": "done" if idx_exists else "incomplete",
                "size_gb": size / (1024**3),
                "tokens_b": tokens / 1e9}
    return {"status": "pending", "size_gb": 0, "tokens_b": 0}


def get_local_stats():
    """获取本机系统资源"""
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        return {
            "cpu": cpu,
            "mem_used_gb": mem.used / (1024**3),
            "mem_total_gb": mem.total / (1024**3),
            "mem_pct": mem.percent,
        }
    except ImportError:
        # 降级到/proc
        try:
            with open("/proc/stat") as f:
                parts = f.readline().split()[1:]
                idle = int(parts[3])
                total = sum(int(x) for x in parts)
            time.sleep(0.5)
            with open("/proc/stat") as f:
                parts = f.readline().split()[1:]
                idle2 = int(parts[3])
                total2 = sum(int(x) for x in parts)
            cpu = (1 - (idle2 - idle) / max(total2 - total, 1)) * 100

            with open("/proc/meminfo") as f:
                mem = {}
                for line in f:
                    p = line.split()
                    mem[p[0].rstrip(":")] = int(p[1])
            total_m = mem.get("MemTotal", 0) / (1024**2)
            avail_m = mem.get("MemAvailable", mem.get("MemFree", 0)) / (1024**2)
            return {
                "cpu": cpu,
                "mem_used_gb": total_m - avail_m,
                "mem_total_gb": total_m,
                "mem_pct": (total_m - avail_m) / total_m * 100 if total_m > 0 else 0,
            }
        except:
            return {"cpu": 0, "mem_used_gb": 0, "mem_total_gb": 0, "mem_pct": 0}


def get_remote_stats(host, user="root"):
    """获取远程节点系统资源"""
    try:
        result = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=3", "-o", "StrictHostKeyChecking=no",
             f"{user}@{host}",
             "cat /proc/stat; echo '---'; cat /proc/meminfo; echo '---'; df -h /mnt/data1 /mnt/models 2>/dev/null | tail -2"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return {"status": "unreachable", "cpu": 0, "mem_pct": 0}

        lines = result.stdout.strip().split('\n')
        # 简化解析
        return {"status": "alive", "cpu": 0, "mem_pct": 0, "raw": result.stdout[:200]}
    except:
        return {"status": "unreachable", "cpu": 0, "mem_pct": 0}


def get_disk_info(path):
    """获取磁盘使用信息"""
    try:
        stat = os.statvfs(path)
        total = stat.f_blocks * stat.f_bsize
        free = stat.f_bavail * stat.f_bsize
        used = total - free
        return {
            "total_gb": total / (1024**3),
            "free_gb": free / (1024**3),
            "used_gb": used / (1024**3),
            "pct": used / total * 100 if total > 0 else 0,
        }
    except:
        return {"total_gb": 0, "free_gb": 0, "used_gb": 0, "pct": 0}


def get_cache_size():
    """获取缓存目录大小"""
    total = 0
    for dirpath, dirnames, filenames in os.walk(CACHE_DIR):
        for f in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except:
                pass
    return total / (1024**3)


def get_recent_logs():
    """获取最近日志"""
    logs = []
    for log_file in sorted(Path(LOG_BASE).glob("*.log"), reverse=True)[:4]:
        try:
            lines = log_file.read_text().strip().split('\n')
            for line in lines[-3:]:
                if line.strip():
                    logs.append(f"[{log_file.stem}] {line.strip()[:100]}")
        except:
            pass
    return logs[-10:]


def check_node_alive(host, user="root"):
    """检查节点是否存活"""
    try:
        result = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=3", "-o", "StrictHostKeyChecking=no",
             f"{user}@{host}", "echo alive"],
            capture_output=True, timeout=5
        )
        return result.returncode == 0
    except:
        return False


def check_docker_running(host, user="root"):
    """检查Docker容器是否在运行"""
    try:
        result = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=3", "-o", "StrictHostKeyChecking=no",
             f"{user}@{host}", "docker inspect -f '{{.State.Running}}' verl 2>/dev/null"],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() == "true"
    except:
        return False


def render_rich():
    """使用rich渲染看板"""
    console = Console()

    # 收集数据
    local_stats = get_local_stats()
    node0_alive = True  # 本机
    node1_alive = check_node_alive(NODE1, NODE1_USER)
    node1_docker = check_docker_running(NODE1, NODE1_USER) if node1_alive else False
    disk_models = get_disk_info("/mnt/models")
    disk_cache = get_disk_info("/mnt/data1")
    cache_size = get_cache_size()
    logs = get_recent_logs()

    # 进度表
    prog_table = Table(title="转换进度", box=box.SIMPLE, show_header=True, header_style="bold")
    prog_table.add_column("数据集")
    prog_table.add_column("Shard")
    prog_table.add_column("节点")
    prog_table.add_column("状态")
    prog_table.add_column("大小")
    prog_table.add_column("Tokens")

    total_tokens = 0
    total_size = 0
    done_count = 0

    for label, out_dir, shard, node in SHARDS:
        info = get_bin_info(out_dir, shard)
        node_short = node.split(".")[-1]
        status_icon = {"done": "✓完成", "incomplete": "⚠不完整", "pending": "○待处理"}[info["status"]]
        prog_table.add_row(
            label.split("/")[0],
            label.split("/")[1],
            f".{node_short}",
            status_icon,
            f"{info['size_gb']:.1f}GB" if info['size_gb'] > 0 else "-",
            f"{info['tokens_b']:.2f}B" if info['tokens_b'] > 0 else "-",
        )
        if info["status"] == "done":
            done_count += 1
            total_tokens += info["tokens_b"]
            total_size += info["size_gb"]

    # 系统资源表
    sys_table = Table(title="系统资源", box=box.SIMPLE, show_header=True, header_style="bold")
    sys_table.add_column("节点")
    sys_table.add_column("状态")
    sys_table.add_column("Docker")
    sys_table.add_column("CPU")
    sys_table.add_column("内存")

    sys_table.add_row(
        f"Node0 (.{NODE0.split('.')[-1]})",
        "● 运行中" if node0_alive else "✕ 不可达",
        "✓" if True else "✕",
        f"{local_stats['cpu']:.1f}%",
        f"{local_stats['mem_used_gb']:.0f}/{local_stats['mem_total_gb']:.0f}GB ({local_stats['mem_pct']:.1f}%)",
    )
    sys_table.add_row(
        f"Node1 (.{NODE1.split('.')[-1]})",
        "● 运行中" if node1_alive else "✕ 不可达",
        "✓ 运行" if node1_docker else "✕ 停止" if node1_alive else "?",
        "-",
        "-",
    )

    # 磁盘表
    disk_table = Table(title="磁盘空间", box=box.SIMPLE, show_header=True, header_style="bold")
    disk_table.add_column("路径")
    disk_table.add_column("总量")
    disk_table.add_column("已用")
    disk_table.add_column("可用")
    disk_table.add_column("使用率")
    disk_table.add_row(
        "/mnt/models (NFS输出)",
        f"{disk_models['total_gb']:.0f}GB",
        f"{disk_models['used_gb']:.0f}GB",
        f"{disk_models['free_gb']:.0f}GB",
        f"{disk_models['pct']:.1f}%",
    )
    disk_table.add_row(
        "/mnt/data1 (本地缓存)",
        f"{disk_cache['total_gb']:.0f}GB",
        f"{disk_cache['used_gb']:.0f}GB",
        f"{disk_cache['free_gb']:.0f}GB",
        f"{disk_cache['pct']:.1f}%",
    )

    # 缓存状态
    cache_text = Text()
    cache_text.append(f"缓存目录: {CACHE_DIR}\n")
    cache_text.append(f"当前缓存大小: {cache_size:.1f}GB\n")
    cache_text.append(f"缓存可用空间: {disk_cache['free_gb']:.0f}GB\n")

    # 汇总
    summary = Text()
    summary.append(f"总进度: {done_count}/{len(SHARDS)} shards完成\n", style="bold cyan")
    summary.append(f"已生成: {total_size:.1f}GB, {total_tokens:.2f}B tokens\n")
    summary.append(f"目标: 20B tokens (fineweb-edu 10B + CCI4 10B)\n")

    # 渲染
    console.clear()
    console.print(Panel(summary, title=f"数据转换看板 - {time.strftime('%Y-%m-%d %H:%M:%S')}"))
    console.print(prog_table)
    console.print(sys_table)
    console.print(disk_table)
    console.print(Panel(cache_text, title="缓存状态"))
    if logs:
        console.print(Panel(Text("\n".join(logs)), title="最近日志"))


def render_plain():
    """纯文本渲染"""
    local_stats = get_local_stats()
    node1_alive = check_node_alive(NODE1, NODE1_USER)
    disk_models = get_disk_info("/mnt/models")
    disk_cache = get_disk_info("/mnt/data1")
    cache_size = get_cache_size()
    logs = get_recent_logs()

    os.system("clear")
    print(f"{'='*70}")
    print(f"数据转换看板 - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")

    total_tokens = 0
    total_size = 0
    done_count = 0

    print(f"\n{'数据集':<18} {'Shard':<12} {'节点':<8} {'状态':<8} {'大小':>8} {'Tokens':>8}")
    print("-" * 70)
    for label, out_dir, shard, node in SHARDS:
        info = get_bin_info(out_dir, shard)
        node_short = node.split(".")[-1]
        status = {"done": "完成", "incomplete": "不完整", "pending": "待处理"}[info["status"]]
        size_str = f"{info['size_gb']:.1f}GB" if info['size_gb'] > 0 else "-"
        tok_str = f"{info['tokens_b']:.2f}B" if info['tokens_b'] > 0 else "-"
        print(f"{label.split('/')[0]:<18} {label.split('/')[1]:<12} .{node_short:<7} {status:<8} {size_str:>8} {tok_str:>8}")
        if info["status"] == "done":
            done_count += 1
            total_tokens += info["tokens_b"]
            total_size += info["size_gb"]

    print(f"\n总进度: {done_count}/{len(SHARDS)} shards完成")
    print(f"已生成: {total_size:.1f}GB, {total_tokens:.2f}B tokens (目标: 20B)")

    print(f"\n--- 系统资源 ---")
    print(f"Node0 (.16): CPU {local_stats['cpu']:.1f}%, 内存 {local_stats['mem_used_gb']:.0f}/{local_stats['mem_total_gb']:.0f}GB")
    print(f"Node1 (.7):  {'运行中' if node1_alive else '不可达'}")

    print(f"\n--- 磁盘空间 ---")
    print(f"/mnt/models: {disk_models['used_gb']:.0f}/{disk_models['total_gb']:.0f}GB, 可用 {disk_models['free_gb']:.0f}GB ({disk_models['pct']:.1f}%)")
    print(f"/mnt/data1:  {disk_cache['used_gb']:.0f}/{disk_cache['total_gb']:.0f}GB, 可用 {disk_cache['free_gb']:.0f}GB ({disk_cache['pct']:.1f}%)")
    print(f"缓存大小: {cache_size:.1f}GB")

    if logs:
        print(f"\n--- 最近日志 ---")
        for log in logs[-5:]:
            print(f"  {log}")

    print(f"{'='*70}")


def main():
    use_rich = RICH
    no_ssh = "--no-ssh" in sys.argv

    if no_ssh:
        global check_node_alive, check_docker_running, get_remote_stats
        check_node_alive = lambda *a: True
        check_docker_running = lambda *a: True

    print("监控启动 (Ctrl+C退出)...")
    try:
        while True:
            if use_rich:
                render_rich()
            else:
                render_plain()
            time.sleep(3)
    except KeyboardInterrupt:
        print("\n监控已停止")


if __name__ == "__main__":
    main()
