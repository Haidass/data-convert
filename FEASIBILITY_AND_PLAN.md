# 数据转换系统改进可行性分析与方案

## 一、现状分析

### 1.1 现有架构

当前数据转换流程由三层组成：

**第一层：preprocess_data.py (核心引擎)**
- 位置：MindSpeed-LLM-v2.3.0/preprocess_data.py
- 功能：加载parquet/jsonl -> HuggingFace tokenize -> Megatron bin/idx序列化
- 并行机制：
  - --n-subs: 将数据集切分为N个子集，用multiprocessing.Pool并行处理
  - --workers: HuggingFace datasets.map()的num_proc参数
  - 子集处理完后，自动合并子集bin/idx文件为最终输出
- 局限：n_subs切分前需要先加载整个数据集到内存(HF datasets的arrow格式)

**第二层：Shell包装脚本 (data_convert_qwen3_pretrain_minicpm-*.sh)**
- 位置：examples/mcore/qwen3/ 下约12个脚本
- 功能：扫描文件 -> 按目标GB大小分组shard -> 交互式选择 -> 并行调用preprocess_data.py
- 多机机制：NODE_RANK/NODE_COUNT环境变量，轮询分配shard
- 各脚本差异仅在配置区(INPUT_BASE, OUTPUT_DIR, PARQUET_TO_BIN_RATIO等)
- 增量支持：检查输出bin/idx文件是否存在来跳过已完成shard

**第三层：合并脚本 (data_merge_*.py)**
- 位置：examples/mcore/qwen3/ 下约7个脚本
- 功能：将多个小bin/idx合并为大文件
- 使用IndexedDatasetBuilder.add_index()拼接

### 1.2 核心问题清单

| 编号 | 问题 | 严重度 | 当前表现 |
|------|------|--------|----------|
| P1 | 脚本大量重复 | 高 | 12个sh脚本，90%代码相同，仅配置区不同 |
| P2 | bin大小基于GB估算而非token | 高 | PARQUET_TO_BIN_RATIO是经验值，不同数据集差异大 |
| P3 | 无采样预览机制 | 高 | 转换前无法确认数据质量，需等转换完才发现问题 |
| P4 | 无数据集混合功能 | 高 | preprocess_data.py支持--interleave-probs但shell脚本未使用 |
| P5 | 多机无容错 | 高 | 节点失败后其shard被静默跳过，无重试无告警 |
| P6 | 参数硬编码 | 中 | workers=32, n-subs=8写死在脚本中 |
| P7 | 无实时监控 | 中 | 只有日志输出，无看板 |
| P8 | 缓存管理粗糙 | 中 | 只在每轮结束后清理，转换中可能撑爆磁盘 |
| P9 | 无版本管理 | 中 | 脚本散落在MindSpeed-LLM examples目录中 |
| P10 | 无空间预检 | 中 | 只显示剩余空间，不判断是否足够 |

---

## 二、可行性分析

### 2.1 Ray分布式框架可行性

**结论：可行但非必须，推荐混合方案。**

分析：

**Ray的优势：**
- 真正的分布式任务调度，自动故障转移和重试
- Ray Dashboard提供实时监控（CPU/内存/任务进度）
- 动态资源感知调度，可自动负载均衡
- 支持actor模式做有状态的进度追踪

**Ray的劣势：**
- 额外依赖（~200MB），需要所有节点安装
- 调度开销：每个task有~1ms的调度延迟
- 核心瓶颈是CPU-bound的tokenization，Ray的分布式优势在单机256核环境下不明显
- Object Store内存开销：Ray需要在节点间传输数据引用

**推荐方案：混合架构**
- 单机模式：multiprocessing.Pool（当前已验证，256核可用）
- 多机模式：SSH编排 + Ray可选
  - 默认用SSH批量启动，各节点独立运行multiprocessing
  - 高级模式可选启用Ray做跨节点任务调度和容错
- 理由：当前瓶颈是tokenizer的CPU计算，不是任务调度。Ray的调度优势在200+核的规模下收益有限，而SSH+轮询方案已经可以工作。Ray作为可选增强而非必需。

**如果不安装Ray的多机容错方案：**
- 主节点通过SSH检查各节点存活状态
- 失败节点的shard自动重新分配到存活节点
- 通过共享NFS上的完成标记文件实现跨节点增量
- 每个shard完成后写入NFS上的done标记，其他节点可认领

### 2.2 Token精确计量可行性

**结论：完全可行，需要改造分shard逻辑。**

当前方案用PARQUET_TO_BIN_RATIO估算：
- parquet字节数 * ratio = 预估bin字节数
- bin字节数 / 4 = token数（Megatron bin用int32，每token 4字节）

精确方案：
1. 采样阶段：从数据集中随机抽取1000条，tokenize后计算平均tokens/条
2. 估算阶段：总条数 * 平均tokens/条 = 总预估tokens
3. 分shard阶段：按目标tokens_per_shard切分（而非按parquet字节）
4. 精确阶段：实际转换时用IndexedDataset的document指针计数

关键代码路径：
- IndexedDatasetBuilder在写入bin时已知每个document的长度
- 可在serialize_to_disk过程中累计token数
- 达到目标tokens时关闭当前builder，开启新shard

### 2.3 数据集混合可行性

**结论：完全可行，preprocess_data.py已有原生支持。**

preprocess_data.py已支持的混合参数：
- --datasets: 多个数据集路径
- --interleave-probs: 采样概率（如"0.1,0.2,0.3,0.4"）
- --mix-strategy: concat/interleave_under/interleave_over

需要做的是：
1. 在外层脚本中支持配置多个数据集及其比例
2. 按比例计算每个数据集的采样条数（支持目标token总量）
3. 调用preprocess_data.py时传入--datasets和--interleave-probs

混合后输出为统一格式的bin/idx文件。

### 2.4 采样预览可行性

**结论：完全可行，利用HuggingFace datasets的streaming模式。**

方案：
1. 用datasets.load_dataset(streaming=True)流式读取前1000条
2. 对每条数据做tokenize，计算tokens数
3. 将样本保存为parquet/jsonl到指定目录
4. 生成统计报告：平均token数、token分布、字段schema、数据样例
5. 等待用户确认后才继续

### 2.5 自动参数调优可行性

**结论：可行，基于系统资源监控动态计算。**

当前硬件：256核CPU，1TB内存

参数调优逻辑：
- n-subs：控制数据集切分粒度
  - 最优值 = min(CPU核心数 // 并行shard数, 数据集条数 // 10000)
  - 太大：进程启动开销 + 内存占用
  - 太小：无法充分利用CPU
- workers（HF map的num_proc）：
  - 与n-subs互斥使用（当前脚本策略是n-subs=32时workers=1）
  - 推荐策略：优先用n-subs做并行，workers保持1（避免内存翻倍）
- 并行shard数：
  - 最优值 = CPU核心数 // (n-subs * 每进程内存占用)
  - 受内存约束：1TB内存 / 每shard约4-8GB = 125-250个并行

动态监控：
- 每秒读取/proc/stat计算CPU利用率
- 读取/proc/meminfo计算可用内存
- 如果CPU利用率<80%则增加并行度，>95%则减少
- 如果内存使用>90%则减少并行shard数

### 2.6 实时进度看板可行性

**结论：可行，用Python的curses/rich库实现终端看板。**

看板数据来源：
- 进度：扫描输出目录中已完成的shard数 / 总shard数
- 占用空间：du -sh 输出目录
- 磁盘剩余：df -h 监控
- 缓存状态：du -sh 缓存目录
- CPU/内存：psutil库
- 执行时间：时间戳差值
- 剩余时间：已完成shard的平均耗时 * 剩余shard数
- 节点状态：SSH ping各节点 + 检查进程存活

---

## 三、改进方案

### 3.1 仓库结构

```
data-convert/
├── README.md
├── FEASIBILITY_AND_PLAN.md          # 本文档
├── requirements.txt
├── config/
│   ├── datasets.yaml                # 数据集注册表（路径、schema、ratio等）
│   ├── nodes.yaml                   # 节点配置（IP、SSH、资源）
│   └── profiles/                    # 转换profile（不同数据集组合的预设）
│       ├── minicpm-dclm-edu.yaml
│       ├── minicpm-fineweb-edu.yaml
│       ├── minicpm-starcoderdata.yaml
│       ├── minicpm-mixed-pretrain.yaml   # 混合数据集profile
│       └── ...
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── scanner.py               # 数据集扫描、文件收集、shard分组
│   │   ├── sampler.py               # 采样预览（1000条样本 + 统计报告）
│   │   ├── converter.py             # 调用preprocess_data.py的核心转换逻辑
│   │   ├── mixer.py                 # 数据集混合（比例、目标token量）
│   │   ├── merger.py                # bin/idx合并（替代data_merge_*.py）
│   │   ├── tokenizer_utils.py       # tokenizer加载、token计数
│   │   └── shard_manager.py         # shard状态管理（增量、跨节点协调）
│   ├── monitor/
│   │   ├── __init__.py
│   │   ├── system_monitor.py        # CPU/内存/磁盘监控
│   │   ├── progress_dashboard.py    # 终端实时看板
│   │   └── node_health.py           # 多节点健康检查
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   ├── single_node.py           # 单机编排
│   │   ├── multi_node.py            # 多机SSH编排
│   │   └── ray_backend.py           # Ray可选后端（未来扩展）
│   └── utils/
│       ├── __init__.py
│       ├── disk_space.py            # 磁盘空间检查和预估
│       ├── cache_manager.py         # 缓存动态清理
│       ├── param_tuner.py           # 自动参数调优
│       └── logger.py                # 日志管理
├── scripts/
│   ├── convert.py                   # 主入口（一键启动）
│   ├── sample_preview.py            # 独立采样预览工具
│   ├── merge_bins.py                # 独立bin合并工具
│   ├── dashboard.py                 # 独立看板工具
│   └── launch_multi_node.sh         # 多机一键启动脚本
├── dataset_scripts/                 # 每个数据集的独立脚本（版本管理）
│   ├── dclm-edu/
│   │   ├── convert.sh               # 旧脚本归档
│   │   └── profile.yaml             # 该数据集的profile
│   ├── fineweb-edu/
│   ├── starcoderdata/
│   ├── c4/
│   ├── skypile/
│   ├── ultrafineweb-l3/
│   ├── map-cc/
│   ├── cci4-wiki/
│   ├── dclm/
│   └── ...
└── tests/
    ├── test_scanner.py
    ├── test_sampler.py
    └── test_shard_manager.py
```

### 3.2 核心模块设计

#### 3.2.1 数据集注册表 (config/datasets.yaml)

```yaml
datasets:
  dclm-edu:
    input_path: "/mnt/models/DATA_INIT/dclm-edu/"
    input_format: "parquet"
    text_field: "text"
    parquet_to_bin_ratio: 1.0       # 估算用，采样后会被实际值替代
    handler: "GeneralPretrainHandler"
    subdirs: ["data"]
    
  fineweb-edu:
    input_path: "/mnt/models/DATA_INIT/fineweb-edu"
    input_format: "parquet"
    text_field: "text"
    parquet_to_bin_ratio: 1.0
    handler: "GeneralPretrainHandler"
    
  starcoderdata:
    input_path: "/mnt/nfs_03_data/starcoderdata"
    input_format: "parquet"
    text_field: "content"
    parquet_to_bin_ratio: 3.34
    handler: "GeneralPretrainHandler"
    subdirs: ["python", "java", "javascript"]  # 按语言分目录

  c4:
    input_path: "/mnt/models/DATA_PROCESSED/c4_processed"
    input_format: "parquet"
    text_field: "text"
    parquet_to_bin_ratio: 0.7
    handler: "GeneralPretrainHandler"
    subdir_pattern: "en_*"

mixes:
  minicpm-pretrain-v1:
    datasets:
      - name: dclm-edu
        ratio: 0.30
      - name: fineweb-edu
        ratio: 0.25
      - name: starcoderdata
        ratio: 0.15
      - name: c4
        ratio: 0.15
      - name: skypile
        ratio: 0.15
    target_tokens: 200_000_000_000  # 200B tokens
    bin_target_tokens: 10_000_000_000  # 每个bin约10B tokens
```

#### 3.2.2 转换Profile (config/profiles/minicpm-dclm-edu.yaml)

```yaml
profile:
  name: "minicpm-dclm-edu"
  description: "DCLM-Edu数据集转MiniCPM tokenizer的bin格式"
  
  # 输入输出
  input:
    dataset: "dclm-edu"           # 引用datasets.yaml中的注册名
    # 或者直接指定路径：
    # path: "/mnt/models/DATA_INIT/dclm-edu/"
  output:
    dir: "/mnt/models/DATA_BIN/CPM/dclm-edu/"
    prefix: "shard"               # 输出文件前缀 shard_000, shard_001...
    
  # Tokenizer
  tokenizer:
    path: "/mnt/models/MiniCPM"   # tokenizer路径
    type: "PretrainedFromHF"
    append_eod: true
    
  # bin文件大小控制
  bin_size:
    target_tokens: 10_000_000_000  # 10B tokens per bin (~40GB)
    # 或者用GB：target_gb: 40
    
  # 缓存
  cache:
    dir: "/mnt/data1"
    auto_clean: true              # 转换中动态清理
    min_free_gb: 50              # 磁盘剩余低于此值时暂停
    
  # 并行参数（auto=自动调优）
  parallel:
    shards: auto                  # 同时处理的shard数
    n_subs: auto                  # 每个shard内分片数
    workers: 1                    # HF map的num_proc
    
  # 采样预览
  sampling:
    enabled: true
    count: 1000
    output: "/mnt/data1/samples/dclm-edu/"
    wait_confirm: true            # 等待用户确认
    
  # 多机
  multi_node:
    enabled: false                # true时启用
    nodes_config: "config/nodes.yaml"
    
  # 日志和监控
  log:
    dir: "/mnt/data1/logs/dclm-edu/"
    dashboard: true               # 启用实时看板
    dashboard_refresh: 2          # 看板刷新间隔(秒)
```

#### 3.2.3 采样预览模块 (src/core/sampler.py) 设计

```
流程：
1. 加载数据集元数据（文件列表、总条数）
2. 用streaming模式读取前1000条
3. 对每条做tokenize，统计：
   - 平均tokens/条
   - tokens分布（百分位）
   - 字段schema和样例
   - 预估总tokens
4. 保存样本到文件（parquet + jsonl）
5. 生成统计报告（Markdown）
6. 如果wait_confirm=true，阻塞等待用户输入y/N

输出示例：
  数据集: dclm-edu
  总文件数: 596 parquet
  采样: 1000条
  平均tokens/条: 847.3
  预估总tokens: 423.5B
  字段: text(string), meta(json)
  样例已保存: /mnt/data1/samples/dclm-edu/sample_1000.parquet
  
  是否继续转换? [y/N]:
```

#### 3.2.4 Token精确分shard (src/core/scanner.py) 设计

```
流程：
1. 扫描所有parquet文件，获取每文件行数（读parquet metadata，不全量加载）
2. 采样计算 avg_tokens_per_row
3. 计算每文件预估tokens = rows * avg_tokens_per_row
4. 按target_tokens_per_bin累积分组：
   - 遍历文件，累加预估tokens
   - 达到target时切分为一个shard
   - 最后一个文件可能跨shard（需在converter中处理截断）
5. 输出shard列表：[{name, files, est_tokens, est_gb}]

关键：parquet metadata包含row_groups的row_count，无需全量读取
  pyarrow.parquet.ParquetFile(path).metadata.num_rows
```

#### 3.2.5 动态缓存管理 (src/utils/cache_manager.py) 设计

```
流程：
1. 转换前：估算缓存需求 = 单个shard的parquet大小 * parallel_shards
2. 检查磁盘剩余空间，如果不足则减少parallel_shards或报错
3. 转换中：每个shard完成后立即清理其临时文件
4. 定期检查（每30秒）：如果缓存目录 > 阈值，清理最旧的已完成shard缓存
5. 如果磁盘剩余 < min_free_gb，暂停新shard启动，等待当前完成并清理

清理目标：
  - HF Arrow缓存（$HF_DATASETS_CACHE 中的 .arrow文件）
  - TMPDIR中的临时文件
  - shard_links软链接目录
  - 不清理：已完成的bin/idx输出文件
```

#### 3.2.6 自动参数调优 (src/utils/param_tuner.py) 设计

```python
# 伪代码
def tune_params(available_cpu, available_mem_gb, dataset_size_gb, parallel_shards_hint=None):
    # 每个shard的内存占用估算
    mem_per_shard = max(4, dataset_size_gb * 0.1)  # 经验值
    
    # 最大并行shard数（受内存约束）
    max_shards_by_mem = int(available_mem_gb * 0.7 / mem_per_shard)
    
    # 最大并行shard数（受CPU约束，每个shard内部用n-subs个进程）
    # 留出20% CPU给系统和看板
    usable_cpu = int(available_cpu * 0.8)
    
    if parallel_shards_hint:
        parallel_shards = min(parallel_shards_hint, max_shards_by_mem)
    else:
        # 平行shard数和n-subs的最优组合
        # 策略：parallel_shards = 2~4, n_subs = usable_cpu / parallel_shards
        parallel_shards = min(4, max_shards_by_mem, usable_cpu // 8)
        parallel_shards = max(1, parallel_shards)
    
    n_subs = max(1, usable_cpu // parallel_shards)
    n_subs = min(n_subs, 64)  # 上限
    
    return {
        "parallel_shards": parallel_shards,
        "n_subs": n_subs,
        "workers": 1,  # 固定1，由n_subs负责并行
    }
```

#### 3.2.7 实时看板 (src/monitor/progress_dashboard.py) 设计

```
看板布局：
┌─────────────────────────────────────────────────────────────┐
│  数据转换看板 - dclm-edu          2024-01-15 14:32:15       │
├─────────────────────────────────────────────────────────────┤
│ 总进度: ████████░░░░░░░░ 8/15 shards (53.3%)                 │
│ 已耗时: 2h 15m 30s    预估剩余: 1h 58m                       │
│                                                             │
│ ┌─系统资源─────────┐  ┌─磁盘空间──────────────────────────┐  │
│ │ CPU:  87.3%      │  │ 输出盘 /mnt/models:               │  │
│ │ 内存: 312/1024GB │  │   使用 4.8T/26T  剩余 22T (19%)   │  │
│ │ 进程: 64/256核   │  │ 缓存盘 /mnt/data1:                │  │
│ └──────────────────┘  │   使用 180G/3.5T 剩余 3.2T (4%)   │  │
│                       │   状态: ● 正常  ○ 清理中           │  │
│ ┌─当前shard─────────┐ └──────────────────────────────────┘  │
│ │ shard_008: 转换中 │                                       │
│ │ 已写入: 8.2B tok  │ ┌─节点状态──────────────────────────┐  │
│ │ 文件: 45/117      │ │ node-0 (.7):  ● 运行中  shard_008 │  │
│ │ 速度: 1.2M tok/s  │ │ node-1 (.22): ● 运行中  shard_009 │  │
│ └──────────────────┘ │ node-2 (.12): ● 运行中  shard_010 │  │
│                       │ node-3 (.16): ○ 空闲              │  │
│ ┌─缓存状态─────────┐ │ node-4 (.18): ✕ 失败(已重分配)     │  │
│ │ 临时文件: 12.3GB  │ └──────────────────────────────────┘  │
│ │ 上次清理: 5分前   │                                       │
│ │ Arrow缓存: 8.1GB  │ ┌─日志──────────────────────────────┐  │
│ └──────────────────┘ │ [14:30] shard_007 完成, 9.8B tokens│  │
│                       │ [14:31] 缓存清理完成, 释放 15GB    │  │
│ ┌─输出统计─────────┐ │ [14:32] node-4 连接失败, shard_011 │  │
│ │ 已完成: 8 shards │ │        已重新分配给 node-3         │  │
│ │ 总bin: 78.4B tok │ │ [14:32] shard_008 进度 45/117      │  │
│ │ 总大小: 313.6 GB  │ └──────────────────────────────────┘  │
│ └──────────────────┘                                       │
└─────────────────────────────────────────────────────────────┘
```

### 3.3 多机容错方案（不依赖Ray）

```
架构：
  主节点 (Orchestrator)
    ├── SSH连接池 -> 各工作节点
    ├── 共享NFS -> shard状态文件（/mnt/models/DATA_BIN/xxx/.shard_status/）
    ├── 健康检查线程 -> 每隔10秒ping各节点
    └── 任务分配线程 -> 动态分配shard给空闲节点

容错流程：
1. 初始：所有shard标记为PENDING
2. 分配：主节点将shard分配给节点，标记为RUNNING
3. 完成：节点完成shard后写入DONE标记到NFS
4. 失败检测：
   - SSH连接失败3次 -> 标记节点为DEAD
   - 该节点的RUNNING shard回退为PENDING
   - 重新分配给其他存活节点
5. 节点恢复：
   - DEAD节点恢复后自动重新加入
   - 通过检查NFS上的DONE标记跳过已完成的shard
6. 最终：所有shard都为DONE时结束

shard状态文件（NFS共享）:
  .shard_status/
    shard_000.json: {"status": "done", "node": ".7", "tokens": 9876543210, "time": 3600}
    shard_001.json: {"status": "running", "node": ".22", "start_time": 1234567890}
    shard_002.json: {"status": "pending"}
```

### 3.4 一键启动脚本设计

**单机模式：**
```bash
# 交互式
python scripts/convert.py --profile config/profiles/minicpm-dclm-edu.yaml

# 非交互式（CI/自动化）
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

**多机模式：**
```bash
# 一键启动（主节点执行）
bash scripts/launch_multi_node.sh \
  --profile config/profiles/minicpm-dclm-edu.yaml \
  --nodes config/nodes.yaml \
  --dashboard

# nodes.yaml:
# nodes:
#   - host: "192.168.10.7"
#     user: "root"
#     key: "~/.ssh/id_rsa"
#     workdir: "/mnt/models/CODE/data-convert"
#   - host: "192.168.10.22"
#     ...
```

### 3.5 数据集混合转换流程

```
混合转换流程：
1. 读取mix配置（数据集列表 + 比例 + 目标tokens）
2. 对每个数据集分别采样预览（各1000条）
   - 计算各数据集的avg_tokens_per_row
   - 显示混合后的预估token分布
   - 等待用户确认
3. 计算各数据集的采样行数：
   dataset_i_rows = (target_tokens * ratio_i) / avg_tokens_per_row_i
4. 方案A（preprocess_data.py原生混合）：
   - 将各数据集的parquet文件软链接到一个混合目录
   - 调用preprocess_data.py --datasets ... --interleave-probs ...
   - 优点：简单，用原生功能
   - 缺点：interleave策略可能不完全按比例（有随机性）
5. 方案B（精确混合，推荐）：
   - 对每个数据集分别转换，输出各自的bin/idx
   - 然后用merger.py按比例从各bin中采样拼接
   - 优点：精确控制比例和目标token量
   - 缺点：需要额外的合并步骤
6. 按target_tokens_per_bin切分输出shard
```

---

## 四、实施计划

### Phase 1: 基础框架 (1-2天)
- [ ] 创建data-convert仓库结构
- [ ] 实现dataset注册表和profile配置加载
- [ ] 实现scanner.py（文件扫描 + parquet metadata读取 + token预估分shard）
- [ ] 实现converter.py（包装preprocess_data.py，支持参数注入）

### Phase 2: 采样与预览 (1天)
- [ ] 实现sampler.py（streaming读取 + tokenize + 统计报告）
- [ ] 实现sample_preview.py独立工具
- [ ] 确认流程：采样 -> 报告 -> 等待确认 -> 继续

### Phase 3: 资源管理 (1天)
- [ ] 实现param_tuner.py（CPU/内存感知的参数调优）
- [ ] 实现cache_manager.py（动态缓存清理 + 磁盘空间预检）
- [ ] 实现disk_space.py（空间预估 + 可行性判断）

### Phase 4: 监控看板 (1-2天)
- [ ] 实现system_monitor.py（psutil系统资源监控）
- [ ] 实现progress_dashboard.py（rich/curses终端看板）
- [ ] 实现node_health.py（多节点健康检查）
- [ ] 实现dashboard.py独立工具

### Phase 5: 多机编排 (1-2天)
- [ ] 实现single_node.py（单机编排流程）
- [ ] 实现multi_node.py（SSH编排 + 容错 + 状态共享）
- [ ] 实现launch_multi_node.sh一键启动
- [ ] 实现shard_manager.py（NFS共享状态 + 增量 + 重分配）

### Phase 6: 数据集混合 (1天)
- [ ] 实现mixer.py（比例计算 + 精确混合）
- [ ] 实现merger.py（bin/idx合并，替代data_merge_*.py）
- [ ] 支持混合profile配置

### Phase 7: 数据集适配 (1天)
- [ ] 将12个现有数据集脚本迁移为dataset_scripts/下的profile
- [ ] 每个数据集的profile独立版本管理
- [ ] 测试各数据集转换正确性

### Phase 8: 集成测试 (1天)
- [ ] 端到端测试：采样 -> 确认 -> 转换 -> 看板 -> 完成
- [ ] 多机测试：2节点容错测试
- [ ] 混合测试：2数据集混合转换

总计：约8-11天

---

## 五、技术选型

| 组件 | 选型 | 理由 |
|------|------|------|
| 配置格式 | YAML | 人类可读，支持引用和嵌套 |
| 终端看板 | rich库 | 已在MindSpeed环境中可用，支持表格/进度条/颜色 |
| 系统监控 | psutil | 跨平台，轻量 |
| 多机编排 | SSH + paramiko | 不引入额外依赖，兼容现有环境 |
| 分布式(可选) | Ray (未来) | 预留接口，不强制依赖 |
| 并行计算 | multiprocessing | 当前已验证，256核可用 |
| 数据加载 | HuggingFace datasets | preprocess_data.py原生支持 |
| Token计数 | tokenizer直接encode | 精确，无估算误差 |
| Parquet元数据 | pyarrow.metadata | 无需全量加载即可获取行数 |

---

## 六、风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|----------|
| Ray引入复杂度过高 | 中 | 中 | 不强制使用Ray，保留SSH方案作为默认 |
| Token精确分shard需要截断parquet | 中 | 中 | 用pyarrow的row_group范围读取，或接受最后一个shard稍大 |
| 多机NFS状态文件竞争 | 低 | 中 | 用文件锁(fcntl)或原子写(临时文件+rename) |
| 看板占用CPU影响转换 | 低 | 低 | 看板用独立进程，刷新间隔2秒，CPU占用<1% |
| 缓存清理误删输出文件 | 低 | 高 | 清理函数严格过滤路径，只删临时文件后缀(.arrow/.lock/.tmp) |
| 动态参数调优不稳定 | 中 | 中 | 设置调优上下限，变化幅度不超过20%，间隔60秒调整一次 |
