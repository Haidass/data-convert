"""
多机编排器 - SSH批量启动、健康检查、故障转移

架构：
  主节点 (本模块)
    ├── SSH连接池 -> 各工作节点
    ├── 共享NFS -> shard状态文件
    ├── 健康检查线程 -> 定期ping各节点
    └── 任务分配 -> 动态分配shard给存活节点

容错机制：
1. 节点失败检测：SSH连接失败3次 -> 标记DEAD
2. 自动重分配：DEAD节点的shard回退为PENDING，重新分配
3. 增量恢复：DEAD节点恢复后自动重新加入
4. 状态共享：通过NFS上的.done文件实现跨节点增量
"""

import os
import time
import json
import subprocess
import threading
from typing import List, Dict, Optional


class MultiNodeOrchestrator:
    def __init__(self, nodes_config: Dict, shards: List[Dict],
                 output_dir: str, profile_path: str,
                 mindspeed_dir: str = "/mnt/models/CODE/MindSpeed-LLM-v2.3.0"):
        self.nodes = nodes_config.get('nodes', [])
        self.settings = nodes_config.get('settings', {})
        self.shards = shards
        self.output_dir = output_dir
        self.profile_path = profile_path
        self.mindspeed_dir = mindspeed_dir
        self.status_dir = self.settings.get('status_path',
                                            os.path.join(output_dir, '.shard_status'))
        os.makedirs(self.status_dir, exist_ok=True)

        self.node_status = {}  # host -> {'status': 'alive'/'dead', 'shards': [], 'last_check': time}
        self._health_thread = None
        self._running = False

    def run(self):
        """启动多机转换"""
        print(f"\n{'='*60}")
        print(f"多机转换启动")
        print(f"节点数: {len(self.nodes)}")
        print(f"总shard数: {len(self.shards)}")
        print(f"状态目录: {self.status_dir}")
        print(f"{'='*60}\n")

        # 初始化节点状态
        for node in self.nodes:
            self.node_status[node['host']] = {
                'status': 'unknown',
                'current_shard': None,
                'last_check': 0,
                'fail_count': 0,
            }

        # 启动健康检查
        self._running = True
        self._health_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        self._health_thread.start()

        # 分配初始shard
        pending = self._get_pending_shards()
        for i, node in enumerate(self.nodes):
            if i < len(pending):
                self._assign_shard(node, pending[i])

        # 主循环：监控进度、重新分配
        while True:
            time.sleep(self.settings.get('health_check_interval', 10))

            done = self._count_done_shards()
            total = len(self.shards)
            print(f"\r进度: {done}/{total} ({done/total*100:.1f}%)", end='', flush=True)

            if done >= total:
                print(f"\n所有shard已完成!")
                break

            # 检查是否有空闲节点可以分配
            pending = self._get_pending_shards()
            alive_nodes = [n for n in self.nodes if self.node_status[n['host']]['status'] == 'alive'
                           and self.node_status[n['host']]['current_shard'] is None]

            for node in alive_nodes:
                if pending:
                    shard = pending.pop(0)
                    self._assign_shard(node, shard)

        self._running = False

    def _health_check_loop(self):
        """健康检查循环"""
        while self._running:
            for node in self.nodes:
                host = node['host']
                alive = self._ping_node(host, node.get('user', 'root'))

                status = self.node_status[host]
                status['last_check'] = time.time()

                if alive:
                    status['status'] = 'alive'
                    status['fail_count'] = 0
                    # 检查当前shard是否完成
                    if status['current_shard']:
                        if self._is_shard_done(status['current_shard']):
                            print(f"\n[节点] {host} 完成 {status['current_shard']}")
                            status['current_shard'] = None
                else:
                    status['fail_count'] += 1
                    if status['fail_count'] >= 3:
                        if status['status'] != 'dead':
                            print(f"\n[节点] {host} 标记为DEAD (连续{status['fail_count']}次失败)")
                        status['status'] = 'dead'
                        # 重分配当前shard
                        if status['current_shard']:
                            shard_name = status['current_shard']
                            # 删除running标记，使其回退为pending
                            run_file = os.path.join(self.status_dir, f"{shard_name}.running")
                            if os.path.exists(run_file):
                                os.remove(run_file)
                            status['current_shard'] = None

            time.sleep(self.settings.get('health_check_interval', 10))

    def _ping_node(self, host: str, user: str) -> bool:
        """检查节点是否存活"""
        try:
            result = subprocess.run(
                ['ssh', '-o', 'ConnectTimeout=5', '-o', 'StrictHostKeyChecking=no',
                 f'{user}@{host}', 'echo alive'],
                capture_output=True, timeout=10
            )
            return result.returncode == 0
        except:
            return False

    def _assign_shard(self, node: Dict, shard_idx: int):
        """分配shard给节点"""
        shard = self.shards[shard_idx]
        host = node['host']

        # 写入running标记
        run_file = os.path.join(self.status_dir, f"{shard['name']}.running")
        with open(run_file, 'w') as f:
            json.dump({
                'shard': shard['name'],
                'node': host,
                'start_time': time.time(),
            }, f)

        # SSH启动转换
        workdir = node.get('workdir', '/mnt/models/CODE/data-convert')
        cmd = (f"cd {workdir} && "
               f"python scripts/convert.py "
               f"--profile {self.profile_path} "
               f"--output {self.output_dir} "
               f"--cache-dir {node.get('cache_dir', '/mnt/data1')} "
               f"--no-confirm "
               f"--shard-indices {shard_idx} "
               f"> {workdir}/logs/{shard['name']}.log 2>&1 &")

        try:
            subprocess.run(
                ['ssh', '-o', 'ConnectTimeout=5', '-o', 'StrictHostKeyChecking=no',
                 f"{node.get('user', 'root')}@{host}", cmd],
                timeout=30
            )
            self.node_status[host]['current_shard'] = shard['name']
            print(f"\n[分配] {shard['name']} -> {host}")
        except Exception as e:
            print(f"\n[错误] 无法在 {host} 上启动: {e}")

    def _get_pending_shards(self) -> List[int]:
        """获取待处理的shard索引"""
        pending = []
        for i, shard in enumerate(self.shards):
            done_file = os.path.join(self.status_dir, f"{shard['name']}.done")
            run_file = os.path.join(self.status_dir, f"{shard['name']}.running")
            if os.path.exists(done_file):
                continue
            if os.path.exists(run_file):
                continue
            pending.append(i)
        return pending

    def _count_done_shards(self) -> int:
        """统计已完成shard数"""
        count = 0
        for shard in self.shards:
            done_file = os.path.join(self.status_dir, f"{shard['name']}.done")
            if os.path.exists(done_file):
                count += 1
        return count

    def _is_shard_done(self, shard_name: str) -> bool:
        done_file = os.path.join(self.status_dir, f"{shard_name}.done")
        return os.path.exists(done_file)
