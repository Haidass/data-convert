"""
数据集采样器 - 抽取样本、tokenize、生成统计报告、等待用户确认

流程：
1. 用HuggingFace datasets streaming模式读取前N条
2. 对每条做tokenize，计算tokens数
3. 保存样本到parquet文件
4. 生成Markdown统计报告
5. 如果配置了wait_confirm，阻塞等待用户输入
"""

import os
import json
import statistics
from typing import Dict, Optional


class DatasetSampler:
    def __init__(self, scan_result: Dict, tokenizer_path: str,
                 text_field: str = "text", sample_count: int = 1000,
                 output_dir: str = "/tmp/data-convert-samples"):
        self.scan_result = scan_result
        self.tokenizer_path = tokenizer_path
        self.text_field = text_field
        self.sample_count = sample_count
        self.output_dir = output_dir
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, trust_remote_code=True)
        return self._tokenizer

    def sample_and_analyze(self) -> Dict:
        """采样并分析数据集"""
        os.makedirs(self.output_dir, exist_ok=True)

        # 读取样本
        samples = self._read_samples()

        if not samples:
            return {
                'error': '无法读取样本数据',
                'sample_count': 0,
            }

        # Tokenize分析
        token_counts = []
        for s in samples:
            text = s.get(self.text_field, '')
            if text:
                tokens = self.tokenizer.encode(text)
                token_counts.append(len(tokens))

        # 统计
        avg_tokens = statistics.mean(token_counts) if token_counts else 0
        median_tokens = statistics.median(token_counts) if token_counts else 0
        p25 = self._percentile(token_counts, 25)
        p75 = self._percentile(token_counts, 75)
        p95 = self._percentile(token_counts, 95)

        total_rows = self.scan_result['total_rows']
        est_total_tokens = avg_tokens * total_rows if total_rows > 0 else 0

        # 保存样本
        sample_file = os.path.join(self.output_dir, f"sample_{self.sample_count}.jsonl")
        with open(sample_file, 'w', encoding='utf-8') as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + '\n')

        # 生成报告
        report_file = os.path.join(self.output_dir, f"sample_report.md")
        self._generate_report(samples, token_counts, {
            'avg_tokens': avg_tokens,
            'median_tokens': median_tokens,
            'p25': p25,
            'p75': p75,
            'p95': p95,
            'total_rows': total_rows,
            'est_total_tokens': est_total_tokens,
            'total_files': self.scan_result['total_files'],
            'total_size_gb': self.scan_result['total_size_gb'],
        }, report_file)

        return {
            'sample_count': len(samples),
            'avg_tokens_per_row': avg_tokens,
            'median_tokens_per_row': median_tokens,
            'p25_tokens': p25,
            'p75_tokens': p75,
            'p95_tokens': p95,
            'est_total_tokens': est_total_tokens / 1e9,  # 转为B
            'total_rows': total_rows,
            'total_files': self.scan_result['total_files'],
            'sample_file': sample_file,
            'report_file': report_file,
            'field_schema': list(samples[0].keys()) if samples else [],
        }

    def _read_samples(self) -> list:
        """用HuggingFace datasets streaming读取样本"""
        from datasets import load_dataset

        files = [f['path'] for f in self.scan_result['files']]
        if not files:
            return []

        fmt = self.scan_result.get('input_format', 'parquet')

        try:
            ds = load_dataset(fmt, data_files=files, split='train', streaming=True)
            samples = []
            for i, item in enumerate(ds):
                if i >= self.sample_count:
                    break
                samples.append(dict(item))
            return samples
        except Exception as e:
            print(f"[WARN] streaming读取失败: {e}")
            # 降级：尝试非streaming读取前N条
            try:
                ds = load_dataset(fmt, data_files=files[:1], split='train')
                samples = [dict(ds[i]) for i in range(min(self.sample_count, len(ds)))]
                return samples
            except Exception as e2:
                print(f"[ERROR] 读取失败: {e2}")
                return []

    def _percentile(self, data, p):
        if not data:
            return 0
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * p / 100
        f = int(k)
        c = k - f
        if f + 1 < len(sorted_data):
            return sorted_data[f] + (sorted_data[f + 1] - sorted_data[f]) * c
        return sorted_data[f]

    def _generate_report(self, samples, token_counts, stats, report_file):
        """生成Markdown统计报告"""
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 数据集采样报告\n\n")
            f.write(f"## 基本信息\n\n")
            f.write(f"- 总文件数: {stats['total_files']}\n")
            f.write(f"- 总行数: {stats['total_rows']:,}\n")
            f.write(f"- 总大小: {stats['total_size_gb']:.1f} GB\n")
            f.write(f"- 采样数: {len(samples)}\n\n")

            f.write(f"## Token统计\n\n")
            f.write(f"| 指标 | 值 |\n|------|----|\n")
            f.write(f"| 平均tokens/条 | {stats['avg_tokens']:.1f} |\n")
            f.write(f"| 中位数 | {stats['median_tokens']:.0f} |\n")
            f.write(f"| P25 | {stats['p25']:.0f} |\n")
            f.write(f"| P75 | {stats['p75']:.0f} |\n")
            f.write(f"| P95 | {stats['p95']:.0f} |\n")
            f.write(f"| 预估总tokens | {stats['est_total_tokens']/1e9:.2f}B |\n\n")

            f.write(f"## 字段Schema\n\n")
            if samples:
                for key in samples[0].keys():
                    val = samples[0][key]
                    val_type = type(val).__name__
                    val_preview = str(val)[:100] if val else "(empty)"
                    f.write(f"- **{key}** ({val_type}): {val_preview}\n")

            f.write(f"\n## 数据样例\n\n")
            for i, s in enumerate(samples[:3]):
                f.write(f"### 样例 {i+1}\n\n")
                text = s.get(self.text_field, '')
                preview = text[:500] if text else "(empty)"
                f.write(f"```\n{preview}\n...\n```\n\n")
