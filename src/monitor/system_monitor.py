"""
系统监控器 - CPU、内存、磁盘使用率实时监控
"""

import os
import time
from typing import Dict


class SystemMonitor:
    def __init__(self):
        try:
            import psutil
            self._psutil = psutil
        except ImportError:
            self._psutil = None
            self._prev_cpu_times = None
            self._prev_time = 0

    def get_system_info(self) -> Dict:
        """获取系统基本信息（静态）"""
        if self._psutil:
            mem = self._psutil.virtual_memory()
            return {
                'cpu_cores': os.cpu_count() or 4,
                'memory_gb': mem.total / (1024**3),
                'cpu_freq_ghz': self._psutil.cpu_freq().current / 1000 if self._psutil.cpu_freq() else 0,
            }
        else:
            # 降级
            mem_gb = 0
            try:
                with open('/proc/meminfo') as f:
                    for line in f:
                        if line.startswith('MemTotal:'):
                            mem_gb = int(line.split()[1]) / (1024**2)
                            break
            except:
                mem_gb = 256
            return {
                'cpu_cores': os.cpu_count() or 4,
                'memory_gb': mem_gb,
                'cpu_freq_ghz': 0,
            }

    def get_realtime_stats(self) -> Dict:
        """获取实时资源使用率"""
        if self._psutil:
            cpu_percent = self._psutil.cpu_percent(interval=0.5)
            mem = self._psutil.virtual_memory()
            disk_io = self._psutil.disk_io_counters()
            return {
                'cpu_percent': cpu_percent,
                'cpu_per_core': self._psutil.cpu_percent(interval=0.5, percpu=True),
                'memory_percent': mem.percent,
                'memory_used_gb': mem.used / (1024**3),
                'memory_total_gb': mem.total / (1024**3),
                'memory_available_gb': mem.available / (1024**3),
                'disk_read_mb': disk_io.read_bytes / (1024**2) if disk_io else 0,
                'disk_write_mb': disk_io.write_bytes / (1024**2) if disk_io else 0,
                'process_count': len(self._psutil.pids()),
            }
        else:
            # 降级：从/proc读取
            return {
                'cpu_percent': self._get_cpu_percent_proc(),
                'memory_percent': self._get_mem_percent_proc(),
                'memory_used_gb': 0,
                'memory_total_gb': 0,
                'memory_available_gb': 0,
            }

    def _get_cpu_percent_proc(self) -> float:
        """从/proc/stat读取CPU使用率"""
        try:
            with open('/proc/stat') as f:
                line = f.readline()
                parts = line.split()
                idle = int(parts[4])
                total = sum(int(x) for x in parts[1:])

            now = time.time()
            if self._prev_cpu_times:
                idle_delta = idle - self._prev_cpu_times[0]
                total_delta = total - self._prev_cpu_times[1]
                if total_delta > 0:
                    usage = (1 - idle_delta / total_delta) * 100
                else:
                    usage = 0
            else:
                usage = 0

            self._prev_cpu_times = (idle, total)
            self._prev_time = now
            return usage
        except:
            return 0

    def _get_mem_percent_proc(self) -> float:
        """从/proc/meminfo读取内存使用率"""
        try:
            with open('/proc/meminfo') as f:
                mem = {}
                for line in f:
                    parts = line.split()
                    key = parts[0].rstrip(':')
                    val = int(parts[1])
                    mem[key] = val

            total = mem.get('MemTotal', 0)
            available = mem.get('MemAvailable', mem.get('MemFree', 0))
            used = total - available
            return (used / total * 100) if total > 0 else 0
        except:
            return 0

    def get_disk_usage(self, path: str) -> Dict:
        """获取指定路径的磁盘使用率"""
        try:
            if self._psutil:
                usage = self._psutil.disk_usage(path)
                return {
                    'total_gb': usage.total / (1024**3),
                    'used_gb': usage.used / (1024**3),
                    'free_gb': usage.free / (1024**3),
                    'percent': usage.percent,
                }
            else:
                stat = os.statvfs(path)
                total = stat.f_blocks * stat.f_bsize
                free = stat.f_bavail * stat.f_bsize
                used = total - free
                return {
                    'total_gb': total / (1024**3),
                    'used_gb': used / (1024**3),
                    'free_gb': free / (1024**3),
                    'percent': used / total * 100 if total > 0 else 0,
                }
        except Exception as e:
            return {'error': str(e), 'total_gb': 0, 'used_gb': 0, 'free_gb': 0, 'percent': 0}


from typing import Dict
