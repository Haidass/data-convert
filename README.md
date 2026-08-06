# data-convert

把 parquet/jsonl 原始数据转成 Megatron bin/idx 格式。支持单机/多机、数据集混合、采样预览、实时监控。

## 快速开始

```bash
cd /mnt/models/CODE/data-convert
python run.py configs/mix_fineweb_cci4.yaml
```


就这一行。框架会自动：采样 -> 等你确认 -> 分shard -> 在两节点Docker容器里并行转换 -> 生成清单。

其他模式：

```bash
python run.py configs/mix_fineweb_cci4.yaml --sample-only   # 只采样看报告
python run.py configs/mix_fineweb_cci4.yaml --skip-sample   # 跳过采样直接转
python run.py configs/mix_fineweb_cci4.yaml --resume         # 增量续转（跳过已完成）
```

实时监控（另开终端）：

```bash
python tools/monitor.py
```

## 写一个新的转换任务

复制一个配置文件改路径就行：

```bash
cp configs/single_fineweb_edu.yaml configs/my_task.yaml
vim configs/my_task.yaml   # 改数据集路径、目标tokens、节点
python run.py configs/my_task.yaml
```

## 配置文件说明

配置文件是纯参数，没有任何逻辑代码。完整字段如下：

```yaml
# ---- 数据集 ----
datasets:
  数据集名称:
    input: "/path/to/data"        # 数据目录
    format: parquet               # parquet / jsonl / json
    text_field: text              # 文本字段名（parquet看schema，jsonl看第一行）
    handler: GeneralPretrainHandler
    subdirs: [sub1, sub2]        # 可选，只扫描这些子目录

# ---- 混合方案 ----
mix:
  target_tokens: 20_000_000_000       # 总目标tokens
  bin_target_tokens: 5_000_000_000    # 每个bin约5B tokens（约20GB）
  ratio:                              # 各数据集占比，加起来=1.0
    数据集A: 0.5
    数据集B: 0.5

# ---- 输出 ----
output:
  base_dir: "/mnt/models/DATA_BIN/CPM"
  subdir:                             # 各数据集在base_dir下的子目录名
    数据集A: "datasetA-bin"
    数据集B: "datasetB-bin"

# ---- 采样预览 ----
sampling:
  count: 1000                   # 每个数据集采样条数
  wait_confirm: true            # 采样后等待用户输入y才继续

# ---- 运行环境（固定，一般不用改）----
runtime:
  docker: verl                  # Docker容器名
  mindspeed_dir: "/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
  tokenizer: "/mnt/models/MODELS/MiniCPM"
  cache_dir: "/mnt/data1/tmp-convert"   # 各节点本地缓存（SSD）
  log_dir: "/mnt/data1/logs/convert"
  append_eod: true

# ---- 并行参数 ----
parallel:
  n_subs: auto                  # auto=按CPU核数自动算，或写数字如128
  workers: 1                    # 固定1，由n_subs负责并行
  shards_per_node: 1            # 每节点同时处理的shard数

# ---- 节点 ----
nodes:
  - host: "110.129.0.16"
    user: root
    alias: "gpu-server-02"
  - host: "110.129.0.7"
    user: root
    alias: "gpu-server-06"

# ---- 监控 ----
monitor:
  enabled: true
  refresh_interval: 3
```

## 已有的配置模板

| 配置文件 | 说明 |
|---------|------|
| `configs/mix_fineweb_cci4.yaml` | fineweb-edu(10B) + CCI4_zh_cc(10B) 混合，双节点，已验证 |
| `configs/single_fineweb_edu.yaml` | 单数据集10B，单节点 |
| `configs/single_starcoderdata.yaml` | 代码数据，按语言子目录，content字段 |

## 仓库结构

```
data-convert/
├── run.py                     # 主入口（所有逻辑都在这里）
├── configs/                   # 配置文件（你写的yaml放这里）
│   ├── mix_fineweb_cci4.yaml
│   ├── single_fineweb_edu.yaml
│   └── single_starcoderdata.yaml
├── tools/                     # 独立工具
│   ├── monitor.py             # 实时监控看板
│   └── quick_stats.py         # 数据集快速统计
├── FEASIBILITY_AND_PLAN.md    # 可行性分析（参考）
└── README.md                  # 本文件
```

## 输出文件

转换完成后输出目录结构：

```
output/base_dir/
├── datasetA-bin/
│   ├── shard_000_text_document.bin    # bin数据（int32，4字节/token）
│   ├── shard_000_text_document.idx    # 索引
│   ├── shard_001_text_document.bin
│   ├── shard_001_text_document.idx
│   └── mix_config.json               # 该数据集的配置和配比记录
├── datasetB-bin/
│   ├── shard_000_text_document.bin
│   ├── ...
│   └── mix_config.json
├── mix_manifest.json                  # 总清单（实际token数、大小、配比）
└── sample_result.json                 # 采样分析结果
```

训练时在 --data-path 中列出所有bin文件路径即可。

## 框架自动处理的事

你不需要关心的（run.py内部处理）：

- Docker容器内环境激活（CANN、conda ms、TORCH_DEVICE_BACKEND_AUTOLOAD=0）
- 采样：流式读取1000条 -> tokenize -> 统计平均tokens/条 -> 估算总量
- shard分组：按目标tokens切分文件 -> 分配到各节点
- symlink创建：各节点本地创建，处理跨子目录同名冲突
- 转换执行：本地用docker exec，远程用SSH+docker exec
- 增量续转：检查输出bin/idx是否存在，自动跳过
- 缓存清理：每个shard完成后清理临时文件（|| true防退出码问题）
- 配置生成：mix_config.json + mix_manifest.json

## 已验证的运行环境

- 硬件：Ascend 910B3 (arm64)，每节点256核CPU
- Docker镜像：swr.cn-south-1.myhuaweicloud.com/ascendhub/verl_pt27_25rc3:a2-arm
- 容器内conda环境：ms (Python 3.10, pyarrow 21, datasets 3.6, transformers 4.57, torch 2.7)
- 转换引擎：MindSpeed-LLM-v2.3.0/preprocess_data.py
- 已验证数据集：fineweb-edu(parquet)、CCI4_zh_cc(jsonl)

## 独立工具

### 数据集快速统计

不转换，只看数据集有多少文件、多少行、多少tokens：

```bash
docker cp tools/quick_stats.py verl:/tmp/
docker exec -w /mnt/models/CODE/MindSpeed-LLM-v2.3.0 verl bash -c \
  "source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && \
   export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\$LD_LIBRARY_PATH && \
   source /root/miniconda3/etc/profile.d/conda.sh && conda activate ms && \
   export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && python3 /tmp/quick_stats.py"
```

### 实时监控看板

转换过程中另开终端运行，显示进度、CPU、磁盘、节点状态：

```bash
python tools/monitor.py
```
