#!/usr/bin/env python3
"""
数据转换主入口 - 一键启动转换流程

用法:
  # 交互式（使用profile配置）
  python scripts/convert.py --profile config/profiles/minicpm-dclm-edu.yaml

  # 命令行覆盖参数
  python scripts/convert.py \
    --profile config/profiles/minicpm-dclm-edu.yaml \
    --input /mnt/models/DATA_INIT/dclm-edu/ \
    --output /mnt/models/DATA_BIN/CPM/dclm-edu/ \
    --tokenizer /mnt/models/MiniCPM \
    --bin-target-tokens 10000000000 \
    --cache-dir /mnt/data1 \
    --no-confirm \
    --dashboard

  # 混合数据集
  python scripts/convert.py --mix minicpm-pretrain-v1 --no-confirm --dashboard

  # 多机模式
  bash scripts/launch_multi_node.sh --profile config/profiles/minicpm-dclm-edu.yaml --nodes config/nodes.yaml
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 添加src到path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from core.scanner import DatasetScanner
from core.sampler import DatasetSampler
from core.converter import DataConverter
from core.mixer import DatasetMixer
from utils.param_tuner import ParamTuner
from utils.cache_manager import CacheManager
from utils.disk_space import DiskSpaceChecker
from monitor.system_monitor import SystemMonitor
from monitor.progress_dashboard import ProgressDashboard


def load_yaml(path):
    """简单YAML加载（避免依赖PyYAML，如果有则用）"""
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        # 降级到json解析（如果yaml不可用）
        print(f"[WARN] PyYAML not installed, please install: pip install pyyaml")
        sys.exit(1)


def merge_config(profile_path, cli_args):
    """合并profile配置和命令行参数，CLI优先"""
    config = load_yaml(profile_path)
    profile = config.get('profile', config)

    # CLI参数覆盖
    if cli_args.input:
        profile.setdefault('input', {})['path'] = cli_args.input
    if cli_args.output:
        profile.setdefault('output', {})['dir'] = cli_args.output
    if cli_args.tokenizer:
        profile.setdefault('tokenizer', {})['path'] = cli_args.tokenizer
    if cli_args.bin_target_tokens:
        profile.setdefault('bin_size', {})['target_tokens'] = cli_args.bin_target_tokens
    if cli_args.cache_dir:
        profile.setdefault('cache', {})['dir'] = cli_args.cache_dir
    if cli_args.no_confirm:
        profile.setdefault('sampling', {})['wait_confirm'] = False
    if cli_args.log_dir:
        profile.setdefault('log', {})['dir'] = cli_args.log_dir

    return profile


def run_conversion(config, dashboard=None):
    """执行完整转换流程"""
    stats = {}

    # 1. 初始化各模块
    print(f"\n{'='*60}")
    print(f"数据转换任务: {config.get('name', 'unnamed')}")
    print(f"{'='*60}")

    # 系统监控
    monitor = SystemMonitor()
    sys_info = monitor.get_system_info()
    print(f"系统: {sys_info['cpu_cores']}核 CPU, {sys_info['memory_gb']:.0f}GB 内存")

    # 磁盘空间检查
    disk_checker = DiskSpaceChecker()
    cache_dir = config.get('cache', {}).get('dir', '/mnt/data1')
    output_dir = config.get('output', {}).get('dir', '/mnt/models/DATA_BIN/')

    disk_info = disk_checker.check_all(cache_dir, output_dir)
    print(f"缓存盘 {cache_dir}: {disk_info['cache']['free_gb']:.0f}GB 可用")
    print(f"输出盘 {output_dir}: {disk_info['output']['free_gb']:.0f}GB 可用")

    # 2. 扫描数据集
    print(f"\n[1/5] 扫描数据集...")
    scanner = DatasetScanner(
        input_path=config['input']['path'],
        input_format=config.get('input', {}).get('format', 'parquet'),
        subdirs=config.get('input', {}).get('subdirs'),
        subdir_pattern=config.get('input', {}).get('subdir_pattern'),
    )
    scan_result = scanner.scan()
    print(f"  找到 {scan_result['total_files']} 个文件, "
          f"{scan_result['total_rows']:,} 行, "
          f"{scan_result['total_size_gb']:.1f} GB")

    # 3. 采样预览
    sampling_config = config.get('sampling', {})
    if sampling_config.get('enabled', True):
        print(f"\n[2/5] 采样预览...")
        sampler = DatasetSampler(
            scan_result=scan_result,
            tokenizer_path=config['tokenizer']['path'],
            text_field=config.get('input', {}).get('text_field', 'text'),
            sample_count=sampling_config.get('count', 1000),
            output_dir=sampling_config.get('output', '/tmp/data-convert-samples'),
        )
        sample_result = sampler.sample_and_analyze()
        print(f"  采样 {sample_result['sample_count']} 条")
        print(f"  平均tokens/条: {sample_result['avg_tokens_per_row']:.1f}")
        print(f"  预估总tokens: {sample_result['est_total_tokens']:.2f}B")
        print(f"  样本已保存: {sample_result['sample_file']}")

        if sampling_config.get('wait_confirm', True):
            print(f"\n  样本统计报告已生成，请检查后确认:")
            print(f"  {sample_result['report_file']}")
            confirm = input(f"\n  是否继续转换? [y/N]: ")
            if confirm.lower() != 'y':
                print("  用户取消，退出。")
                return {'status': 'cancelled', 'sample_result': sample_result}

        stats['sample'] = sample_result

    # 4. 按token精确分shard
    print(f"\n[3/5] 按token分shard...")
    bin_target_tokens = config.get('bin_size', {}).get('target_tokens', 10_000_000_000)
    avg_tokens_per_row = stats.get('sample', {}).get('avg_tokens_per_row', 0)
    if avg_tokens_per_row == 0:
        # 没有采样时用parquet_to_bin_ratio估算
        ratio = config.get('input', {}).get('parquet_to_bin_ratio', 1.0)
        avg_tokens_per_row = None  # scanner会用ratio估算

    shards = scanner.create_shards_by_tokens(
        target_tokens_per_shard=bin_target_tokens,
        avg_tokens_per_row=avg_tokens_per_row,
    )
    print(f"  分为 {len(shards)} 个shard (目标 {bin_target_tokens/1e9:.0f}B tokens/shard)")
    for i, s in enumerate(shards[:5]):
        print(f"    shard_{i:03d}: {s['file_count']} files, ~{s['est_tokens']/1e9:.1f}B tokens, ~{s['est_gb']:.1f}GB")
    if len(shards) > 5:
        print(f"    ... 共 {len(shards)} 个shard")

    # 5. 参数调优
    print(f"\n[4/5] 自动调优参数...")
    tuner = ParamTuner()
    tuned = tuner.tune(
        available_cpu=sys_info['cpu_cores'],
        available_mem_gb=sys_info['memory_gb'],
        dataset_size_gb=scan_result['total_size_gb'],
        avg_shard_gb=sum(s['est_gb'] for s in shards) / len(shards),
    )
    print(f"  parallel_shards: {tuned['parallel_shards']}")
    print(f"  n_subs: {tuned['n_subs']}")
    print(f"  workers: {tuned['workers']}")

    # 磁盘空间预检
    est_cache_needed = sum(s['est_gb'] for s in shards[:tuned['parallel_shards']]) * 2  # 输入+临时
    if disk_info['cache']['free_gb'] < est_cache_needed:
        print(f"  [WARN] 缓存空间不足: 需要 ~{est_cache_needed:.0f}GB, "
              f"可用 {disk_info['cache']['free_gb']:.0f}GB")
        print(f"  将减少并行度...")
        tuned = tuner.reduce_parallelism(tuned, disk_info['cache']['free_gb'], est_cache_needed)
        print(f"  调整后: parallel_shards={tuned['parallel_shards']}")

    # 6. 启动转换
    print(f"\n[5/5] 开始转换...")
    cache_mgr = CacheManager(
        cache_dir=cache_dir,
        auto_clean=config.get('cache', {}).get('auto_clean', True),
        min_free_gb=config.get('cache', {}).get('min_free_gb', 50),
    )

    converter = DataConverter(
        shards=shards,
        output_dir=config['output']['dir'],
        output_prefix=config.get('output', {}).get('prefix', 'shard'),
        tokenizer_path=config['tokenizer']['path'],
        tokenizer_type=config.get('tokenizer', {}).get('type', 'PretrainedFromHF'),
        handler_name=config.get('input', {}).get('handler', 'GeneralPretrainHandler'),
        text_field=config.get('input', {}).get('text_field', 'text'),
        append_eod=config.get('tokenizer', {}).get('append_eod', True),
        cache_dir=cache_dir,
        parallel_shards=tuned['parallel_shards'],
        n_subs=tuned['n_subs'],
        workers=tuned['workers'],
        mindspeed_dir="/mnt/models/CODE/MindSpeed-LLM-v2.3.0",
        cache_manager=cache_mgr,
        log_dir=config.get('log', {}).get('dir', '/mnt/data1/logs'),
    )

    if dashboard and config.get('log', {}).get('dashboard', True):
        # 在后台启动看板
        dashboard = ProgressDashboard(
            converter=converter,
            monitor=monitor,
            cache_manager=cache_mgr,
            refresh_interval=config.get('log', {}).get('dashboard_refresh', 2),
        )
        dashboard.start()

    result = converter.run_all_shards()

    if dashboard:
        dashboard.stop()

    # 7. 输出最终统计
    print(f"\n{'='*60}")
    print(f"转换完成!")
    print(f"{'='*60}")
    print(f"成功: {result['completed']}, 失败: {result['failed']}")
    print(f"总耗时: {result['total_time']:.0f}秒 ({result['total_time']/60:.1f}分钟)")
    print(f"总bin大小: {result['total_bin_gb']:.1f} GB")
    print(f"总tokens: {result['total_tokens']:.2f}B")
    print(f"输出目录: {config['output']['dir']}")
    print(f"清单文件: {result['manifest_file']}")

    return result


def run_mix_conversion(mix_name, mix_config, datasets_config, dashboard=False):
    """执行混合数据集转换"""
    print(f"\n{'='*60}")
    print(f"混合数据集转换: {mix_name}")
    print(f"{'='*60}")

    mixer = DatasetMixer(
        mix_config=mix_config,
        datasets_config=datasets_config,
    )

    # 1. 对每个数据集采样
    print(f"\n[1/4] 对各数据集采样预览...")
    sample_results = mixer.sample_all_datasets()
    for name, result in sample_results.items():
        print(f"  {name}: {result['avg_tokens_per_row']:.1f} tokens/行, "
              f"预估 {result['est_total_tokens']:.1f}B tokens")

    # 2. 计算精确采样量
    print(f"\n[2/4] 计算混合比例...")
    plan = mixer.compute_mix_plan(sample_results)
    for name, item in plan.items():
        print(f"  {name}: ratio={item['ratio']:.2f}, "
              f"target_tokens={item['target_tokens']/1e9:.1f}B, "
              f"need_rows={item['need_rows']:,}")

    total_tokens = sum(item['target_tokens'] for item in plan.values())
    print(f"  总目标tokens: {total_tokens/1e9:.1f}B")

    # 3. 等待确认
    confirm = input(f"\n  确认混合方案? [y/N]: ")
    if confirm.lower() != 'y':
        print("  用户取消，退出。")
        return

    # 4. 执行转换
    print(f"\n[3/4] 分数据集转换...")
    print(f"[4/4] 按比例混合合并...")
    # ... 实际调用converter和merger

    return {'status': 'not_implemented'}


def main():
    parser = argparse.ArgumentParser(description="数据转换工具")
    parser.add_argument('--profile', type=str, help='Profile YAML文件路径')
    parser.add_argument('--mix', type=str, help='混合数据集名称（引用datasets.yaml中的mixes）')
    parser.add_argument('--datasets-config', type=str,
                        default='config/datasets.yaml', help='数据集注册表路径')
    parser.add_argument('--input', type=str, help='输入路径（覆盖profile）')
    parser.add_argument('--output', type=str, help='输出目录（覆盖profile）')
    parser.add_argument('--tokenizer', type=str, help='tokenizer路径（覆盖profile）')
    parser.add_argument('--bin-target-tokens', type=int, help='每个bin的目标token数')
    parser.add_argument('--cache-dir', type=str, help='缓存目录')
    parser.add_argument('--log-dir', type=str, help='日志目录')
    parser.add_argument('--no-confirm', action='store_true', help='跳过确认提示')
    parser.add_argument('--dashboard', action='store_true', help='启用实时看板')
    parser.add_argument('--nodes', type=str, help='多机节点配置（启用多机模式）')
    parser.add_argument('--sample-only', action='store_true', help='仅采样预览，不转换')

    args = parser.parse_args()

    if args.mix:
        # 混合模式
        config = load_yaml(args.datasets_config)
        if args.mix not in config.get('mixes', {}):
            print(f"错误: 混合配方 '{args.mix}' 不在 {args.datasets_config} 中")
            sys.exit(1)
        run_mix_conversion(args.mix, config['mixes'][args.mix], config, args.dashboard)

    elif args.profile:
        config = merge_config(args.profile, args)
        if args.sample_only:
            # 仅采样
            print("仅采样模式")
            # TODO: 调用sampler独立运行
        elif args.nodes:
            # 多机模式
            print("多机模式，请使用: bash scripts/launch_multi_node.sh")
            print(f"  --profile {args.profile} --nodes {args.nodes}")
        else:
            run_conversion(config, args.dashboard)

    else:
        parser.print_help()
        print("\n示例:")
        print("  python scripts/convert.py --profile config/profiles/minicpm-dclm-edu.yaml --dashboard")
        print("  python scripts/convert.py --mix minicpm-pretrain-v1 --no-confirm")
        print("  python scripts/convert.py --profile xxx.yaml --sample-only")


if __name__ == '__main__':
    main()
