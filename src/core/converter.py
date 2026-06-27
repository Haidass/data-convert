"""
数据转换器 - 调用preprocess_data.py进行实际的parquet->bin转换

核心功能：
1. 管理shard队列（增量、跳过已完成）
2. 调用preprocess_data.py进行转换
3. 并行管理（parallel_shards个shard同时转换）
4. 缓存清理（每个shard完成后清理）
5. 进度追踪（供看板读取）
"""

import os
import sys
import time
import json
import subprocess
import shutil
from pathlib import Path
from typing import List, Dict, Optional
from multiprocessing import Process, Queue as MPQueue


class DataConverter:
    def __init__(self, shards: List[Dict], output_dir: str,
                 output_prefix: str = "shard", tokenizer_path: str = "",
                 tokenizer_type: str = "PretrainedFromHF",
                 handler_name: str = "GeneralPretrainHandler",
                 text_field: str = "text", append_eod: bool = True,
                 cache_dir: str = "/tmp", parallel_shards: int = 2,
                 n_subs: int = 8, workers: int = 1,
                 mindspeed_dir: str = "/mnt/models/CODE/MindSpeed-LLM-v2.3.0",
                 cache_manager=None, log_dir: str = "/tmp/logs"):

        self.shards = shards
        self.output_dir = output_dir
        self.output_prefix = output_prefix
        self.tokenizer_path = tokenizer_path
        self.tokenizer_type = tokenizer_type
        self.handler_name = handler_name
        self.text_field = text_field
        self.append_eod = append_eod
        self.cache_dir = cache_dir
        self.parallel_shards = parallel_shards
        self.n_subs = n_subs
        self.workers = workers
        self.mindspeed_dir = mindspeed_dir
        self.cache_manager = cache_manager
        self.log_dir = log_dir

        # 进度状态（供看板读取）
        self.status = {
            'total_shards': len(shards),
            'completed': 0,
            'failed': 0,
            'running': [],
            'pending': list(range(len(shards))),
            'start_time': None,
            'current_shard_tokens': 0,
            'current_shard_files_done': 0,
            'current_shard_files_total': 0,
            'total_bin_bytes': 0,
            'total_tokens': 0,
            'errors': [],
        }

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def run_all_shards(self) -> Dict:
        """运行所有shard转换"""
        self.status['start_time'] = time.time()
        total_start = time.time()

        # 过滤已完成的shard（增量）
        todo_indices = []
        for i, shard in enumerate(self.shards):
            if self._is_shard_done(shard):
                self.status['completed'] += 1
                self.status['total_bin_bytes'] += self._get_shard_bin_size(shard)
                print(f"[跳过] {shard['name']} 已完成")
            else:
                todo_indices.append(i)

        self.status['pending'] = todo_indices

        if not todo_indices:
            print("所有shard已完成，无需转换。")
            return self._final_result(time.time() - total_start)

        # 分轮处理
        completed = self.status['completed']
        failed = 0

        for batch_start in range(0, len(todo_indices), self.parallel_shards):
            batch = todo_indices[batch_start:batch_start + self.parallel_shards]
            self.status['running'] = batch
            self.status['pending'] = todo_indices[batch_start + self.parallel_shards:]

            print(f"\n--- 处理批次 {batch_start // self.parallel_shards + 1} ---")

            # 启动并行进程
            processes = []
            for shard_idx in batch:
                p = Process(target=self._process_shard_wrapper, args=(shard_idx,))
                p.start()
                processes.append(p)

            # 等待完成
            for p in processes:
                p.join()

            # 检查结果
            for shard_idx in batch:
                shard = self.shards[shard_idx]
                if self._is_shard_done(shard):
                    completed += 1
                    self.status['completed'] = completed
                    self.status['total_bin_bytes'] += self._get_shard_bin_size(shard)
                else:
                    failed += 1
                    self.status['failed'] = failed
                    self.status['errors'].append(f"{shard['name']} 转换失败")

            # 清理缓存
            if self.cache_manager:
                self.cache_manager.cleanup_after_batch(batch)

        return self._final_result(time.time() - total_start)

    def _process_shard_wrapper(self, shard_idx: int):
        """进程入口：处理单个shard"""
        shard = self.shards[shard_idx]
        try:
            self._process_shard(shard)
        except Exception as e:
            print(f"[ERROR] {shard['name']}: {e}")
            # 写入错误标记
            err_file = os.path.join(self.output_dir, f".{shard['name']}.error")
            with open(err_file, 'w') as f:
                f.write(str(e))

    def _process_shard(self, shard: Dict):
        """处理单个shard：创建软链接 -> 调用preprocess_data.py -> 验证输出"""
        shard_name = shard['name']
        print(f"[开始] {shard_name} - {time.strftime('%H:%M:%S')}")

        # 创建软链接目录
        link_dir = os.path.join(self.cache_dir, "shard_links", shard_name)
        os.makedirs(link_dir, exist_ok=True)
        # 清理旧链接
        for old in os.listdir(link_dir):
            if old.endswith('.parquet') or old.endswith('.jsonl'):
                os.remove(os.path.join(link_dir, old))

        for f_info in shard['files']:
            src = f_info['path']
            dst = os.path.join(link_dir, os.path.basename(src))
            os.symlink(src, dst)

        # 构建preprocess_data.py命令
        output_prefix = os.path.join(self.output_dir, shard_name)
        cmd = [
            sys.executable,
            os.path.join(self.mindspeed_dir, "preprocess_data.py"),
            "--input", link_dir,
            "--tokenizer-name-or-path", self.tokenizer_path,
            "--tokenizer-type", self.tokenizer_type,
            "--handler-name", self.handler_name,
            "--output-prefix", output_prefix,
            "--json-keys", self.text_field,
            "--cache-dir", self.cache_dir,
            "--workers", str(self.workers),
            "--n-subs", str(self.n_subs),
            "--log-interval", "10000",
        ]
        if self.append_eod:
            cmd.append("--append-eod")

        # 执行
        log_file = os.path.join(self.log_dir, f"{shard_name}.log")
        with open(log_file, 'w') as lf:
            result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                     cwd=self.mindspeed_dir)

        if result.returncode != 0:
            raise Exception(f"preprocess_data.py退出码 {result.returncode}, 查看日志: {log_file}")

        # 验证输出
        bin_file = f"{output_prefix}_text_document.bin"
        idx_file = f"{output_prefix}_text_document.idx"
        if not (os.path.exists(bin_file) and os.path.getsize(bin_file) > 0 and
                os.path.exists(idx_file) and os.path.getsize(idx_file) > 0):
            raise Exception(f"输出文件不完整: {bin_file}")

        # 写入完成标记
        done_file = os.path.join(self.output_dir, f".{shard_name}.done")
        bin_size = os.path.getsize(bin_file)
        tokens = bin_size / 4  # int32 = 4 bytes/token
        with open(done_file, 'w') as f:
            json.dump({
                'shard': shard_name,
                'bin_file': bin_file,
                'bin_size': bin_size,
                'tokens': tokens,
                'files': [fi['path'] for fi in shard['files']],
                'timestamp': time.time(),
            }, f, indent=2)

        print(f"[完成] {shard_name} - {bin_size / (1024**3):.1f}GB - {tokens/1e9:.2f}B tokens")

        # 清理软链接
        shutil.rmtree(link_dir, ignore_errors=True)

    def _is_shard_done(self, shard: Dict) -> bool:
        """检查shard是否已完成"""
        bin_file = os.path.join(self.output_dir, f"{shard['name']}_text_document.bin")
        idx_file = os.path.join(self.output_dir, f"{shard['name']}_text_document.idx")
        return (os.path.exists(bin_file) and os.path.getsize(bin_file) > 0 and
                os.path.exists(idx_file) and os.path.getsize(idx_file) > 0)

    def _get_shard_bin_size(self, shard: Dict) -> int:
        """获取已完成shard的bin文件大小"""
        bin_file = os.path.join(self.output_dir, f"{shard['name']}_text_document.bin")
        return os.path.getsize(bin_file) if os.path.exists(bin_file) else 0

    def _final_result(self, total_time: float) -> Dict:
        """生成最终结果和manifest"""
        total_bin_bytes = self.status['total_bin_bytes']
        total_tokens = total_bin_bytes / 4

        # 生成manifest
        manifest_file = os.path.join(self.output_dir, "shard_manifest.txt")
        with open(manifest_file, 'w') as f:
            f.write(f"# 数据转换清单\n")
            f.write(f"# 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 总shard数: {len(self.shards)}\n")
            f.write(f"# 总bin大小: {total_bin_bytes / (1024**3):.1f} GB\n")
            f.write(f"# 总tokens: {total_tokens / 1e9:.2f}B\n\n")

            for shard in self.shards:
                bin_file = os.path.join(self.output_dir, f"{shard['name']}_text_document.bin")
                if os.path.exists(bin_file):
                    size = os.path.getsize(bin_file)
                    tokens = size / 4
                    f.write(f"# {shard['name']}: {size/(1024**3):.1f}GB, {tokens/1e9:.2f}B tokens, "
                            f"{shard['file_count']} source files\n")
                    for fi in shard['files']:
                        f.write(f"  {fi['path']}\n")
                    f.write("\n")

        return {
            'completed': self.status['completed'],
            'failed': self.status['failed'],
            'total_time': total_time,
            'total_bin_gb': total_bin_bytes / (1024**3),
            'total_tokens': total_tokens / 1e9,
            'manifest_file': manifest_file,
            'errors': self.status['errors'],
        }

    def get_progress(self) -> Dict:
        """获取当前进度（供看板调用）"""
        elapsed = time.time() - self.status['start_time'] if self.status['start_time'] else 0
        done = self.status['completed'] + self.status['failed']
        total = self.status['total_shards']
        remaining = total - done

        if done > 0 and elapsed > 0:
            avg_time_per_shard = elapsed / done
            est_remaining = avg_time_per_shard * remaining
        else:
            est_remaining = 0

        return {
            'total': total,
            'completed': self.status['completed'],
            'failed': self.status['failed'],
            'running': len(self.status['running']),
            'pending': len(self.status['pending']),
            'elapsed_seconds': elapsed,
            'est_remaining_seconds': est_remaining,
            'total_bin_gb': self.status['total_bin_bytes'] / (1024**3),
            'total_tokens': self.status['total_bin_bytes'] / 4 / 1e9,
            'errors': self.status['errors'],
        }
