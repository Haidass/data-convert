"""
磁盘空间检查器 - 预估空间需求、判断可行性
"""

import os


class DiskSpaceChecker:
    def get_disk_info(self, path: str) -> Dict:
        """获取路径所在磁盘的信息"""
        try:
            stat = os.statvfs(path)
            total = stat.f_blocks * stat.f_bsize
            free = stat.f_bavail * stat.f_bsize
            used = total - free
            return {
                'path': path,
                'total_gb': total / (1024**3),
                'free_gb': free / (1024**3),
                'used_gb': used / (1024**3),
                'usage_pct': used / total * 100 if total > 0 else 0,
            }
        except Exception as e:
            return {
                'path': path,
                'total_gb': 0,
                'free_gb': 0,
                'used_gb': 0,
                'usage_pct': 0,
                'error': str(e),
            }

    def check_all(self, cache_dir: str, output_dir: str) -> Dict:
        """检查缓存盘和输出盘"""
        # 确保目录存在
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(os.path.dirname(output_dir), exist_ok=True)

        return {
            'cache': self.get_disk_info(cache_dir),
            'output': self.get_disk_info(os.path.dirname(output_dir) or '/'),
        }

    def estimate_output_size(self, total_tokens: float) -> float:
        """根据token数预估输出bin大小（GB）"""
        # Megatron bin: int32 = 4 bytes/token
        # idx文件约为bin的1-2%
        bin_gb = total_tokens * 4 / (1024**3)
        idx_gb = bin_gb * 0.02
        return bin_gb + idx_gb

    def estimate_cache_needed(self, input_size_gb: float, parallel_shards: int) -> float:
        """预估缓存需求"""
        # 每个并行shard需要：输入parquet大小 + HF Arrow临时（约1.5倍）
        per_shard = input_size_gb * 1.5
        return per_shard * parallel_shards

    def check_feasibility(self, cache_dir: str, output_dir: str,
                          input_size_gb: float, est_output_tokens: float,
                          parallel_shards: int) -> Dict:
        """综合可行性判断"""
        disk = self.check_all(cache_dir, output_dir)
        cache_needed = self.estimate_cache_needed(input_size_gb, parallel_shards)
        output_needed = self.estimate_output_size(est_output_tokens)

        cache_ok = disk['cache']['free_gb'] > cache_needed
        output_ok = disk['output']['free_gb'] > output_needed

        return {
            'cache': {
                'free_gb': disk['cache']['free_gb'],
                'needed_gb': cache_needed,
                'sufficient': cache_ok,
                'deficit_gb': max(0, cache_needed - disk['cache']['free_gb']),
            },
            'output': {
                'free_gb': disk['output']['free_gb'],
                'needed_gb': output_needed,
                'sufficient': output_ok,
                'deficit_gb': max(0, output_needed - disk['output']['free_gb']),
            },
            'feasible': cache_ok and output_ok,
            'recommendation': self._recommend(cache_ok, output_ok,
                                              cache_needed, output_needed,
                                              disk),
        }

    def _recommend(self, cache_ok, output_ok, cache_needed, output_needed, disk):
        if cache_ok and output_ok:
            return "空间充足，可以开始转换。"
        recs = []
        if not cache_ok:
            recs.append(f"缓存空间不足: 需要 {cache_needed:.0f}GB, "
                        f"可用 {disk['cache']['free_gb']:.0f}GB. "
                        f"建议: 1)更换缓存目录 2)减少并行度 3)清理旧缓存")
        if not output_ok:
            recs.append(f"输出空间不足: 需要 {output_needed:.0f}GB, "
                        f"可用 {disk['output']['free_gb']:.0f}GB. "
                        f"建议: 1)更换输出目录 2)清理旧数据")
        return " | ".join(recs)


from typing import Dict
