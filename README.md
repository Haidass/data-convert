# Data-Convert 数据转换系统

将parquet/jsonl等原始数据转换为Megatron-LM bin/idx格式的工具，支持单机/多机、数据集混合、采样预览、实时监控。

## 快速开始

### 单机转换

```bash
# 交互式（采样 -> 确认 -> 转换）
python scripts/convert.py --profile config/profiles/minicpm-dclm-edu.yaml --dashboard

# 非交互式
python scripts/convert.py \
  --profile config/profiles/minicpm-dclm-edu.yaml \
  --input /mnt/models/DATA_INIT/dclm-edu/ \
  --output /mnt/models/DATA_BIN/CPM/dclm-edu/ \
  --tokenizer /mnt/models/MiniCPM \
  --bin-target-tokens 10000000000 \
  --cache-dir /mnt/data1 \
  --no-confirm \
  --dashboard
```

### 仅采样预览（不转换）

```bash
python scripts/convert.py \
  --profile config/profiles/minicpm-dclm-edu.yaml \
  --sample-only
```

### 混合数据集

```bash
python scripts/convert.py --mix minicpm-pretrain-v1 --no-confirm --dashboard
```

### 多机转换

```bash
# 编辑节点配置
vim config/nodes.yaml

# 一键启动（主节点执行）
bash scripts/launch_multi_node.sh \
  --profile config/profiles/minicpm-dclm-edu.yaml \
  --nodes config/nodes.yaml \
  --dashboard
```

## 核心功能

| 功能 | 说明 |
|------|------|
| Token精确分shard | 按目标token数（如10B/shard）切分，而非按GB估算 |
| 采样预览 | 转换前抽取1000条，tokenize统计，等待用户确认 |
| 数据集混合 | 多数据集按比例混合，支持目标token总量 |
| 自动参数调优 | 根据CPU/内存动态计算n-subs、parallel_shards |
| 缓存动态清理 | 每批shard完成后自动清理临时文件 |
| 磁盘空间预检 | 转换前预估缓存和输出空间需求 |
| 多机容错 | 节点失败自动重分配shard，不整体崩溃 |
| 实时看板 | 进度、CPU、内存、磁盘、缓存、节点状态实时展示 |

## 仓库结构

```
data-convert/
├── config/              # 配置文件
│   ├── datasets.yaml    # 数据集注册表（路径、schema、混合比例）
│   ├── nodes.yaml       # 多机节点配置
│   └── profiles/        # 每个数据集的转换profile
├── src/
│   ├── core/            # 核心逻辑（扫描、采样、转换、混合、合并）
│   ├── monitor/         # 监控（系统资源、看板、节点健康）
│   ├── orchestrator/    # 编排（单机、多机SSH）
│   └── utils/           # 工具（参数调优、缓存管理、磁盘检查）
├── scripts/             # 入口脚本
│   ├── convert.py       # 主入口
│   └── launch_multi_node.sh
├── dataset_scripts/     # 各数据集独立脚本（版本管理）
└── tests/
```

## 新增数据集

1. 在 `config/datasets.yaml` 中注册数据集
2. 创建 `config/profiles/<dataset-name>.yaml`
3. 运行 `python scripts/convert.py --profile config/profiles/<dataset-name>.yaml`

## 依赖

- Python 3.8+
- pyarrow (parquet元数据读取)
- transformers (tokenizer加载)
- datasets (HuggingFace数据集加载)
- pyyaml (配置文件)
- psutil (系统监控，可选)
- rich (终端看板，可选)

核心转换依赖MindSpeed-LLM的preprocess_data.py和megatron的IndexedDataset。

## 与现有脚本的关系

本系统替代了散落在 `MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/` 下的：
- `data_convert_qwen3_pretrain_minicpm-*.sh` (12个脚本) -> 统一为profile配置
- `data_merge_*.py` (7个脚本) -> 统一为merger模块
- `data_convert_quick.sh` (流式管道) -> 兼容在converter中

详见 `FEASIBILITY_AND_PLAN.md` 中的完整分析。
