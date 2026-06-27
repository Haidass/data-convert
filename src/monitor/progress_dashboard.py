"""
实时进度看板 - 终端实时展示转换进展

使用rich库实现（如果不可用则降级到简单文本输出）

展示内容：
- 总进度（进度条）
- 已耗时 / 预估剩余时间
- CPU利用率 / 内存占用
- 磁盘空间（输出盘 + 缓存盘）
- 缓存状态（大小、是否清理中）
- 当前shard进度
- 节点状态（多机模式）
- 日志流（最近5条）
"""

import os
import sys
import time
import threading
from typing import Dict, Optional


class ProgressDashboard:
    def __init__(self, converter=None, monitor=None, cache_manager=None,
                 node_health=None, refresh_interval: int = 2):
        self.converter = converter
        self.monitor = monitor
        self.cache_manager = cache_manager
        self.node_health = node_health
        self.refresh_interval = refresh_interval
        self._running = False
        self._thread = None
        self._logs = []

        try:
            from rich.console import Console
            from rich.layout import Layout
            from rich.panel import Panel
            from rich.table import Table
            from rich.progress import Progress
            from rich.live import Live
            from rich.text import Text
            self._rich = True
            self._console = Console()
        except ImportError:
            self._rich = False

    def start(self):
        """启动看板（后台线程）"""
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """停止看板"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def add_log(self, message: str):
        """添加日志条目"""
        timestamp = time.strftime('%H:%M:%S')
        self._logs.append(f"[{timestamp}] {message}")
        if len(self._logs) > 20:
            self._logs = self._logs[-20:]

    def _run_loop(self):
        """看板主循环"""
        while self._running:
            self._render()
            time.sleep(self.refresh_interval)

    def _render(self):
        """渲染一帧"""
        if self._rich:
            self._render_rich()
        else:
            self._render_plain()

    def _render_rich(self):
        """使用rich渲染"""
        from rich.panel import Panel
        from rich.table import Table
        from rich.layout import Layout
        from rich.text import Text
        from rich import box

        # 收集数据
        progress = self.converter.get_progress() if self.converter else {}
        sys_stats = self.monitor.get_realtime_stats() if self.monitor else {}
        cache_stats = self.cache_manager.check_space() if self.cache_manager else {}

        # 进度信息
        done = progress.get('completed', 0) + progress.get('failed', 0)
        total = progress.get('total', 0)
        pct = (done / total * 100) if total > 0 else 0
        elapsed = progress.get('elapsed_seconds', 0)
        remaining = progress.get('est_remaining_seconds', 0)

        # 构建表格
        layout = Layout()

        # 进度面板
        prog_text = Text()
        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = '█' * filled + '░' * (bar_len - filled)
        prog_text.append(f" {bar} {done}/{total} ({pct:.1f}%)\n", style="cyan")
        prog_text.append(f" 已耗时: {self._fmt_time(elapsed)}    预估剩余: {self._fmt_time(remaining)}\n")

        # 系统资源表
        sys_table = Table(title="系统资源", box=box.SIMPLE, show_header=True)
        sys_table.add_column("指标", style="bold")
        sys_table.add_column("值")
        sys_table.add_row("CPU", f"{sys_stats.get('cpu_percent', 0):.1f}%")
        sys_table.add_row("内存", f"{sys_stats.get('memory_used_gb', 0):.0f}/{sys_stats.get('memory_total_gb', 0):.0f}GB ({sys_stats.get('memory_percent', 0):.1f}%)")
        sys_table.add_row("可用内存", f"{sys_stats.get('memory_available_gb', 0):.0f}GB")

        # 磁盘表
        disk_table = Table(title="磁盘空间", box=box.SIMPLE, show_header=True)
        disk_table.add_column("路径", style="bold")
        disk_table.add_column("总量")
        disk_table.add_column("已用")
        disk_table.add_column("可用")
        disk_table.add_column("使用率")
        disk_table.add_row("缓存", f"{cache_stats.get('total_gb',0):.0f}G", f"{cache_stats.get('used_gb',0):.0f}G", f"{cache_stats.get('free_gb',0):.0f}G", f"{cache_stats.get('usage_pct',0):.1f}%")

        # 输出统计
        out_table = Table(title="输出统计", box=box.SIMPLE, show_header=True)
        out_table.add_column("指标", style="bold")
        out_table.add_column("值")
        out_table.add_row("已完成shard", f"{progress.get('completed', 0)}")
        out_table.add_row("失败shard", f"{progress.get('failed', 0)}")
        out_table.add_row("总bin大小", f"{progress.get('total_bin_gb', 0):.1f} GB")
        out_table.add_row("总tokens", f"{progress.get('total_tokens', 0):.2f}B")

        # 日志
        log_text = Text()
        for log in self._logs[-5:]:
            log_text.append(log + "\n")

        # 渲染
        self._console.clear()
        self._console.print(Panel(prog_text, title=f"数据转换看板 - {time.strftime('%Y-%m-%d %H:%M:%S')}"))
        self._console.print(sys_table, style="white")
        self._console.print(disk_table, style="white")
        self._console.print(out_table, style="white")
        if self._logs:
            self._console.print(Panel(log_text, title="日志"))
        if progress.get('errors'):
            err_text = Text()
            for err in progress['errors'][-3:]:
                err_text.append(f"  ✗ {err}\n", style="red")
            self._console.print(Panel(err_text, title="错误"))

    def _render_plain(self):
        """纯文本渲染（无rich依赖时）"""
        os.system('clear')
        progress = self.converter.get_progress() if self.converter else {}
        sys_stats = self.monitor.get_realtime_stats() if self.monitor else {}
        cache_stats = self.cache_manager.check_space() if self.cache_manager else {}

        done = progress.get('completed', 0) + progress.get('failed', 0)
        total = progress.get('total', 0)
        pct = (done / total * 100) if total > 0 else 0
        elapsed = progress.get('elapsed_seconds', 0)
        remaining = progress.get('est_remaining_seconds', 0)

        print(f"{'='*60}")
        print(f"数据转换看板 - {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")
        print(f"进度: {done}/{total} ({pct:.1f}%)")
        print(f"已耗时: {self._fmt_time(elapsed)}  预估剩余: {self._fmt_time(remaining)}")
        print(f"")
        print(f"CPU: {sys_stats.get('cpu_percent', 0):.1f}%  "
              f"内存: {sys_stats.get('memory_used_gb', 0):.0f}/{sys_stats.get('memory_total_gb', 0):.0f}GB")
        print(f"缓存盘: {cache_stats.get('free_gb', 0):.0f}GB可用 ({cache_stats.get('usage_pct', 0):.1f}%使用)")
        print(f"")
        print(f"已完成: {progress.get('completed', 0)}  失败: {progress.get('failed', 0)}")
        print(f"总bin: {progress.get('total_bin_gb', 0):.1f}GB  总tokens: {progress.get('total_tokens', 0):.2f}B")
        print(f"")
        if self._logs:
            print("最近日志:")
            for log in self._logs[-5:]:
                print(f"  {log}")
        if progress.get('errors'):
            print(f"\n错误:")
            for err in progress['errors'][-3:]:
                print(f"  ✗ {err}")
        print(f"{'='*60}")

    def _fmt_time(self, seconds: float) -> str:
        """格式化时间"""
        if seconds <= 0:
            return "计算中..."
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h {m}m"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"
