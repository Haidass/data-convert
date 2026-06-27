"""
参数自动调优器 - 根据CPU/内存/数据大小动态计算最优并行参数

策略：
- 优先用n-subs做并行（进程内分片），workers保持1（避免HF datasets内存翻倍）
- parallel_shards控制同时处理的shard数
- 总并行进程数 = parallel_shards * n_subs
- 目标：总并行进程数 = CPU核心数 * 0.8（留20%给系统和看板）
"""

import os


class ParamTuner:
    def __init__(self):
        self.cpu_cores = os.cpu_count() or 4
        try:
            import psutil
            self.mem_gb = psutil.virtual_memory().total / (1024**3)
        except ImportError:
            # 降级：读/proc/meminfo
            try:
                with open('/proc/meminfo') as f:
                    for line in f:
                        if line.startswith('MemTotal:'):
                            self.mem_gb = int(line.split()[1]) / (1024**2)
                            break
            except:
                self.mem_gb = 256  # 默认值

    def tune(self, available_cpu: int = None, available_mem_gb: float = None,
             dataset_size_gb: float = 0, avg_shard_gb: float = 0,
             parallel_shards_hint: int = None) -> Dict:
        """
        计算最优参数

        Returns:
            {"parallel_shards": int, "n_subs": int, "workers": int}
        """
        cpu = available_cpu or self.cpu_cores
        mem = available_mem_gb or self.mem_gb

        # 每个shard的内存占用估算
        # HF datasets加载parquet时内存约为文件大小的1.5-2倍
        mem_per_shard = max(4, avg_shard_gb * 2.0) if avg_shard_gb > 0 else 8

        # 最大并行shard数（受内存约束，使用70%内存）
        max_shards_by_mem = int(mem * 0.7 / mem_per_shard)
        max_shards_by_mem = max(1, max_shards_by_mem)

        # 可用CPU（留20%给系统）
        usable_cpu = max(1, int(cpu * 0.8))

        if parallel_shards_hint:
            parallel_shards = min(parallel_shards_hint, max_shards_by_mem)
        else:
            # 策略：parallel_shards = 2~4，n_subs = usable_cpu / parallel_shards
            # 如果内存充足，用更多parallel_shards；如果CPU多，用更多n_subs
            parallel_shards = min(4, max_shards_by_mem, usable_cpu // 8)
            parallel_shards = max(1, parallel_shards)

        # n_subs = 剩余CPU / parallel_shards
        n_subs = max(1, usable_cpu // parallel_shards)
        n_subs = min(n_subs, 64)  # 上限64
        n_subs = max(1, n_subs)

        return {
            "parallel_shards": parallel_shards,
            "n_subs": n_subs,
            "workers": 1,  # 固定1，由n_subs负责并行
            "_reasoning": f"cpu={cpu}, mem={mem:.0f}GB, "
                          f"mem_per_shard={mem_per_shard:.1f}GB, "
                          f"max_by_mem={max_shards_by_mem}, "
                          f"usable_cpu={usable_cpu}",
        }

    def reduce_parallelism(self, current: Dict, free_gb: float, needed_gb: float) -> Dict:
        """磁盘空间不足时减少并行度"""
        parallel = current['parallel_shards']
        while parallel > 1:
            parallel -= 1
            per_shard_mem = needed_gb / current['parallel_shards']
            new_needed = per_shard_mem * parallel
            if new_needed < free_gb:
                break

        n_subs = max(1, int(os.cpu_count() * 0.8) // parallel)
        return {
            "parallel_shards": parallel,
            "n_subs": min(n_subs, 64),
            "workers": 1,
        }

    def auto_adjust_during_run(self, current: Dict, cpu_usage: float,
                                mem_usage: float) -> Dict:
        """
        运行中动态调整（每60秒调用一次）

        规则：
        - CPU < 60%: 增加n_subs（+2）
        - CPU > 95%: 减少n_subs（-2）
        - 内存 > 90%: 减少parallel_shards（-1）
        - 内存 < 50%: 可以增加parallel_shards（+1）
        """
        adjusted = dict(current)
        n_subs = adjusted['n_subs']
        parallel = adjusted['parallel_shards']

        if cpu_usage < 60 and n_subs < 64:
            n_subs = min(64, n_subs + 2)
        elif cpu_usage > 95 and n_subs > 2:
            n_subs = max(2, n_subs - 2)

        if mem_usage > 90 and parallel > 1:
            parallel = max(1, parallel - 1)
        elif mem_usage < 50 and parallel < 8:
            parallel = min(8, parallel + 1)

        adjusted['n_subs'] = n_subs
        adjusted['parallel_shards'] = parallel
        return adjusted


from typing import Dict
