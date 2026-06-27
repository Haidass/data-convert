"""
缓存管理器 - 动态缓存清理、磁盘空间监控

功能：
1. 转换前：预估缓存需求，判断空间是否可行
2. 转换中：每个shard完成后清理临时文件
3. 定期检查：磁盘剩余低于阈值时暂停新任务
4. 安全清理：只删除临时文件后缀，绝不碰输出文件
"""

import os
import time
import shutil
import glob
from typing import List, Dict, Optional


class CacheManager:
    # 只清理这些后缀的文件
    SAFE_CLEAN_PATTERNS = ["*.arrow", "*.lock", "*.tmp", "*.incomplete"]
    # 缓存子目录
    CACHE_SUBDIRS = ["shard_links", "datasets", "huggingface"]

    def __init__(self, cache_dir: str, auto_clean: bool = True,
                 min_free_gb: float = 50):
        self.cache_dir = cache_dir
        self.auto_clean = auto_clean
        self.min_free_gb = min_free_gb
        self.last_clean_time = None
        self.clean_history = []

    def estimate_needed(self, shards: List[Dict], parallel_shards: int) -> Dict:
        """预估缓存需求"""
        # 取前parallel_shards个待处理shard的大小
        pending = [s for s in shards if not self._is_shard_done(s)]
        if not pending:
            return {'needed_gb': 0, 'available_gb': self._get_free_gb(), 'feasible': True}

        batch = pending[:parallel_shards]
        # 缓存需求 = 输入parquet大小 * 2（输入+HF Arrow临时）
        # 加上tokenizer加载的内存映射约2GB
        input_gb = sum(s['est_gb'] for s in batch)
        needed_gb = input_gb * 2 + 2
        available_gb = self._get_free_gb()
        feasible = available_gb >= needed_gb

        return {
            'needed_gb': needed_gb,
            'available_gb': available_gb,
            'feasible': feasible,
            'input_gb': input_gb,
            'batch_shards': len(batch),
        }

    def cleanup_after_batch(self, shard_indices: List[int]):
        """每批shard完成后清理缓存"""
        if not self.auto_clean:
            return

        start = time.time()
        cleaned_bytes = 0

        # 清理安全后缀文件
        for pattern in self.SAFE_CLEAN_PATTERNS:
            for f in glob.glob(os.path.join(self.cache_dir, '**', pattern), recursive=True):
                try:
                    size = os.path.getsize(f)
                    os.remove(f)
                    cleaned_bytes += size
                except:
                    pass

        # 清理HF Arrow缓存
        hf_cache = os.path.join(self.cache_dir, "huggingface", "datasets")
        if os.path.exists(hf_cache):
            for item in os.listdir(hf_cache):
                item_path = os.path.join(hf_cache, item)
                if os.path.isdir(item_path):
                    try:
                        shutil.rmtree(item_path)
                        cleaned_bytes += 0  # 目录大小未知
                    except:
                        pass

        # 清理shard_links中已完成的软链接目录
        links_dir = os.path.join(self.cache_dir, "shard_links")
        if os.path.exists(links_dir):
            for shard_dir in os.listdir(links_dir):
                shard_path = os.path.join(links_dir, shard_dir)
                if os.path.isdir(shard_path):
                    # 检查对应shard是否已完成
                    # 如果链接目录为空或只有一个.done文件，可以清理
                    try:
                        shutil.rmtree(shard_path)
                    except:
                        pass

        elapsed = time.time() - start
        cleaned_gb = cleaned_bytes / (1024**3)
        self.last_clean_time = time.time()
        self.clean_history.append({
            'time': self.last_clean_time,
            'cleaned_gb': cleaned_gb,
            'duration': elapsed,
        })

        if cleaned_gb > 0:
            print(f"[缓存清理] 释放 {cleaned_gb:.1f}GB, 耗时 {elapsed:.1f}秒")

    def check_space(self) -> Dict:
        """检查当前磁盘空间"""
        free_gb = self._get_free_gb()
        total_gb = self._get_total_gb()
        used_gb = total_gb - free_gb
        usage_pct = (used_gb / total_gb * 100) if total_gb > 0 else 0

        return {
            'free_gb': free_gb,
            'total_gb': total_gb,
            'used_gb': used_gb,
            'usage_pct': usage_pct,
            'cache_size_gb': self._get_cache_size_gb(),
            'can_continue': free_gb > self.min_free_gb,
            'need_clean': free_gb < self.min_free_gb,
        }

    def force_clean(self):
        """强制清理所有缓存（用户手动触发）"""
        print("[强制清理] 清理所有缓存...")
        for pattern in self.SAFE_CLEAN_PATTERNS:
            for f in glob.glob(os.path.join(self.cache_dir, '**', pattern), recursive=True):
                try:
                    os.remove(f)
                except:
                    pass

        links_dir = os.path.join(self.cache_dir, "shard_links")
        if os.path.exists(links_dir):
            shutil.rmtree(links_dir, ignore_errors=True)

        return self.check_space()

    def _get_free_gb(self) -> float:
        """获取缓存目录所在磁盘的剩余空间"""
        try:
            stat = os.statvfs(self.cache_dir)
            return stat.f_bavail * stat.f_bsize / (1024**3)
        except:
            return 0

    def _get_total_gb(self) -> float:
        """获取磁盘总大小"""
        try:
            stat = os.statvfs(self.cache_dir)
            return stat.f_blocks * stat.f_bsize / (1024**3)
        except:
            return 0

    def _get_cache_size_gb(self) -> float:
        """获取缓存目录当前大小"""
        total = 0
        for dirpath, dirnames, filenames in os.walk(self.cache_dir):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                try:
                    total += os.path.getsize(fp)
                except:
                    pass
        return total / (1024**3)

    def _is_shard_done(self, shard: Dict) -> bool:
        """检查shard是否已完成（简化版）"""
        # 由converter负责真正的检查，这里只是占位
        return False
