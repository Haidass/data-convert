"""
数据集混合器 - 计算混合比例、精确采样量

流程：
1. 读取mix配置（数据集列表 + 比例 + 目标tokens）
2. 对每个数据集采样，获取avg_tokens_per_row
3. 计算各数据集需要的行数 = (target_tokens * ratio) / avg_tokens_per_row
4. 生成混合计划
"""

import os
import sys
from typing import Dict, List


class DatasetMixer:
    def __init__(self, mix_config: Dict, datasets_config: Dict):
        self.mix_config = mix_config
        self.datasets_config = datasets_config

    def sample_all_datasets(self) -> Dict:
        """对所有数据集采样"""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from core.scanner import DatasetScanner
        from core.sampler import DatasetSampler

        results = {}
        for item in self.mix_config['datasets']:
            name = item['name']
            ds_config = self.datasets_config['datasets'].get(name)
            if not ds_config:
                print(f"[WARN] 数据集 {name} 不在注册表中，跳过")
                continue

            scanner = DatasetScanner(
                input_path=ds_config['input_path'],
                input_format=ds_config.get('input_format', 'parquet'),
                subdirs=ds_config.get('subdirs'),
                subdir_pattern=ds_config.get('subdir_pattern'),
            )
            scan_result = scanner.scan()

            sampler = DatasetSampler(
                scan_result=scan_result,
                tokenizer_path=self.mix_config.get('tokenizer_path', ''),
                text_field=ds_config.get('text_field', 'text'),
                sample_count=1000,
                output_dir=f"/tmp/data-convert-samples/{name}",
            )
            sample_result = sampler.sample_and_analyze()
            results[name] = sample_result

        return results

    def compute_mix_plan(self, sample_results: Dict) -> Dict:
        """计算混合计划"""
        target_tokens = self.mix_config.get('target_tokens', 0)
        bin_target = self.mix_config.get('bin_target_tokens', 10_000_000_000)

        plan = {}
        for item in self.mix_config['datasets']:
            name = item['name']
            ratio = item['ratio']

            if name not in sample_results:
                continue

            sample = sample_results[name]
            avg_tokens = sample.get('avg_tokens_per_row', 0)

            target_for_ds = target_tokens * ratio
            need_rows = int(target_for_ds / avg_tokens) if avg_tokens > 0 else 0

            plan[name] = {
                'ratio': ratio,
                'target_tokens': target_for_ds,
                'need_rows': need_rows,
                'avg_tokens_per_row': avg_tokens,
                'available_rows': sample.get('total_rows', 0),
                'sufficient': need_rows <= sample.get('total_rows', 0),
            }

            if not plan[name]['sufficient']:
                print(f"[WARN] {name} 数据不足: 需要 {need_rows:,} 行, "
                      f"可用 {sample.get('total_rows', 0):,} 行")

        # 计算bin数量
        num_bins = (target_tokens + bin_target - 1) // bin_target if bin_target > 0 else 1

        return {
            'plan': plan,
            'total_target_tokens': target_tokens,
            'bin_target_tokens': bin_target,
            'num_bins': num_bins,
        }

    def generate_mix_script(self, plan: Dict) -> str:
        """生成混合转换脚本（调用preprocess_data.py的--datasets和--interleave-probs）"""
        lines = ["#!/bin/bash", "# 自动生成的混合数据集转换脚本", ""]
        lines.append(f"# 目标tokens: {plan['total_target_tokens'] / 1e9:.1f}B")
        lines.append(f"# bin目标: {plan['bin_target_tokens'] / 1e9:.0f}B tokens/bin")
        lines.append(f"# 预计bin数: {plan['num_bins']}")
        lines.append("")

        # 构建interleave-probs
        probs = []
        datasets = []
        for name, item in plan['plan'].items():
            probs.append(f"{item['ratio']:.4f}")
            ds_config = self.datasets_config['datasets'][name]
            datasets.append(ds_config['input_path'])

        lines.append(f"PROBS=\"{','.join(probs)}\"")
        lines.append(f"DATASETS=\"{' '.join(datasets)}\"")
        lines.append("")

        # preprocess_data.py命令
        lines.append(f"python ./preprocess_data.py \\")
        lines.append(f"  --datasets $DATASETS \\")
        lines.append(f"  --interleave-probs \"$PROBS\" \\")
        lines.append(f"  --mix-strategy interleave_under \\")
        lines.append(f"  --tokenizer-name-or-path {self.mix_config.get('tokenizer_path', '')} \\")
        lines.append(f"  --tokenizer-type PretrainedFromHF \\")
        lines.append(f"  --handler-name GeneralPretrainHandler \\")
        lines.append(f"  --output-prefix {self.mix_config.get('output_dir', '/mnt/models/DATA_BIN/CPM/mixed')}/mixed \\")
        lines.append(f"  --json-keys text \\")
        lines.append(f"  --append-eod \\")
        lines.append(f"  --workers 1 \\")
        lines.append(f"  --n-subs 32 \\")
        lines.append(f"  --log-interval 10000")

        return '\n'.join(lines)
