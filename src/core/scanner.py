"""
数据集扫描器 - 扫描文件、读取parquet元数据、按token精确分shard

关键能力：
1. 扫描parquet/jsonl/json文件
2. 用pyarrow读取parquet metadata获取行数（不全量加载）
3. 按目标token数精确分shard（而非按GB估算）
"""

import os
import glob
import json
from pathlib import Path
from typing import List, Dict, Optional


class DatasetScanner:
    def __init__(self, input_path: str, input_format: str = "parquet",
                 subdirs: List[str] = None, subdir_pattern: str = None,
                 subdir_mode: str = "merge"):
        """
        Args:
            input_path: 输入根目录
            input_format: 文件格式 (parquet/jsonl/json)
            subdirs: 要扫描的子目录列表，None则扫描根目录
            subdir_pattern: 子目录glob模式（如 "en_*"）
            subdir_mode: "merge"=所有子目录合并扫描, "per_subdir"=每个子目录独立
        """
        self.input_path = input_path
        self.input_format = input_format
        self.subdirs = subdirs
        self.subdir_pattern = subdir_pattern
        self.subdir_mode = subdir_mode

    def scan(self) -> Dict:
        """扫描数据集，返回文件列表和统计信息"""
        files = self._collect_files()

        if self.input_format == "parquet":
            file_infos = self._scan_parquet_files(files)
        else:
            file_infos = self._scan_other_files(files)

        total_rows = sum(f['rows'] for f in file_infos)
        total_bytes = sum(f['size_bytes'] for f in file_infos)
        total_gb = total_bytes / (1024**3)

        return {
            'files': file_infos,
            'total_files': len(file_infos),
            'total_rows': total_rows,
            'total_size_bytes': total_bytes,
            'total_size_gb': total_gb,
            'input_format': self.input_format,
            'input_path': self.input_path,
        }

    def _collect_files(self) -> List[str]:
        """收集所有数据文件"""
        files = []

        if self.subdirs:
            for subdir in self.subdirs:
                subdir_path = os.path.join(self.input_path, subdir)
                files.extend(self._glob_files(subdir_path))
        elif self.subdir_pattern:
            # 用glob模式匹配子目录
            matched_dirs = sorted(glob.glob(os.path.join(self.input_path, self.subdir_pattern)))
            for d in matched_dirs:
                files.extend(self._glob_files(d))
        else:
            files.extend(self._glob_files(self.input_path))

        return sorted(files)

    def _glob_files(self, directory: str) -> List[str]:
        """在目录中查找指定格式的文件"""
        ext_map = {
            'parquet': '*.parquet',
            'jsonl': '*.jsonl',
            'json': '*.json',
            'arrow': '*.arrow',
            'txt': '*.txt',
        }
        pattern = ext_map.get(self.input_format, f'*.{self.input_format}')
        return glob.glob(os.path.join(directory, '**', pattern), recursive=True)

    def _scan_parquet_files(self, files: List[str]) -> List[Dict]:
        """用pyarrow读取parquet元数据，获取行数"""
        try:
            import pyarrow.parquet as pq
        except ImportError:
            # 降级：只获取文件大小
            return [{'path': f, 'rows': 0, 'size_bytes': os.path.getsize(f),
                     'size_gb': os.path.getsize(f) / (1024**3)} for f in files]

        file_infos = []
        for f in files:
            try:
                pf = pq.ParquetFile(f)
                rows = pf.metadata.num_rows
            except Exception as e:
                # 读取失败时用文件大小估算
                rows = 0
                print(f"[WARN] 无法读取parquet元数据 {f}: {e}")

            size = os.path.getsize(f)
            file_infos.append({
                'path': f,
                'rows': rows,
                'size_bytes': size,
                'size_gb': size / (1024**3),
            })

        return file_infos

    def _scan_other_files(self, files: List[str]) -> List[Dict]:
        """非parquet文件，只获取大小"""
        return [{'path': f, 'rows': 0, 'size_bytes': os.path.getsize(f),
                 'size_gb': os.path.getsize(f) / (1024**3)} for f in files]

    def create_shards_by_tokens(self, target_tokens_per_shard: int,
                                avg_tokens_per_row: Optional[float] = None,
                                parquet_to_bin_ratio: float = 1.0) -> List[Dict]:
        """
        按目标token数分shard

        Args:
            target_tokens_per_shard: 每个shard的目标token数
            avg_tokens_per_row: 平均每行tokens数（来自采样）。None则用parquet字节估算
            parquet_to_bin_ratio: parquet字节到bin字节的比率（avg_tokens_per_row为None时使用）

        Returns:
            shard列表，每个shard包含文件列表、预估token数、预估GB
        """
        scan_result = self.scan()
        files = scan_result['files']

        shards = []
        current_files = []
        current_tokens = 0
        current_bytes = 0
        shard_idx = 0

        for f in files:
            if avg_tokens_per_row and f['rows'] > 0:
                # 用采样得到的精确值
                file_tokens = f['rows'] * avg_tokens_per_row
            else:
                # 用parquet字节估算: bin_bytes = parquet_bytes * ratio, tokens = bin_bytes / 4
                file_tokens = f['size_bytes'] * parquet_to_bin_ratio / 4

            new_tokens = current_tokens + file_tokens

            if current_tokens == 0 or new_tokens <= target_tokens_per_shard:
                current_files.append(f)
                current_tokens = new_tokens
                current_bytes += f['size_bytes']
            else:
                # 当前shard已满，保存并开始新shard
                shards.append(self._make_shard(shard_idx, current_files,
                                               current_tokens, current_bytes))
                shard_idx += 1
                current_files = [f]
                current_tokens = file_tokens
                current_bytes = f['size_bytes']

        # 最后一个shard
        if current_files:
            shards.append(self._make_shard(shard_idx, current_files,
                                           current_tokens, current_bytes))

        return shards

    def create_shards_by_gb(self, target_gb_per_shard: float,
                            parquet_to_bin_ratio: float = 1.0) -> List[Dict]:
        """按目标GB分shard（兼容旧逻辑）"""
        target_bytes = target_gb_per_shard * (1024**3) / parquet_to_bin_ratio

        scan_result = self.scan()
        files = scan_result['files']

        shards = []
        current_files = []
        current_bytes = 0
        shard_idx = 0

        for f in files:
            new_bytes = current_bytes + f['size_bytes']
            if current_bytes == 0 or new_bytes <= target_bytes:
                current_files.append(f)
                current_bytes = new_bytes
            else:
                shards.append(self._make_shard(shard_idx, current_files,
                                               current_bytes * parquet_to_bin_ratio / 4,
                                               current_bytes))
                shard_idx += 1
                current_files = [f]
                current_bytes = f['size_bytes']

        if current_files:
            shards.append(self._make_shard(shard_idx, current_files,
                                           current_bytes * parquet_to_bin_ratio / 4,
                                           current_bytes))

        return shards

    def _make_shard(self, idx: int, files: List[Dict], est_tokens: float,
                    est_bytes: int) -> Dict:
        return {
            'name': f"shard_{idx:03d}",
            'index': idx,
            'files': files,
            'file_count': len(files),
            'est_tokens': est_tokens,
            'est_gb': est_bytes / (1024**3),
            'est_bin_gb': est_tokens * 4 / (1024**3),  # tokens * 4 bytes/token
        }

    def get_per_subdir_shards(self, target_tokens_per_shard: int,
                              avg_tokens_per_row: Optional[float] = None) -> Dict[str, List[Dict]]:
        """按子目录独立分shard（用于starcoderdata等按语言分目录的场景）"""
        if not self.subdirs:
            return {'all': self.create_shards_by_tokens(target_tokens_per_shard, avg_tokens_per_row)}

        result = {}
        for subdir in self.subdirs:
            subdir_scanner = DatasetScanner(
                input_path=self.input_path,
                input_format=self.input_format,
                subdirs=[subdir],
            )
            result[subdir] = subdir_scanner.create_shards_by_tokens(
                target_tokens_per_shard, avg_tokens_per_row
            )

        return result
