#!/bin/bash
###############################################################################
# Node1远程转换脚本 - 在110.129.0.7上运行
# 通过SSH从主节点调用，在Docker verl容器内执行转换
###############################################################################

set -euo pipefail

MINDSPEED_DIR="/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
DATA_CONVERT_DIR="/mnt/models/CODE/data-convert"
TOKENIZER_PATH="/mnt/models/MODELS/MiniCPM"
SAMPLE_OUTPUT="/mnt/models/DATA_BIN/CPM/sample_result.json"
FW_OUTPUT="/mnt/models/DATA_BIN/CPM/fineweb-edu-10BT"
CCI_OUTPUT="/mnt/models/DATA_BIN/CPM/cci4-zh-cc-10BT"
CACHE_DIR="/mnt/data1/tmp-mix-20bt"
LOG_BASE="/mnt/data1/logs/mix-20bt"
CONTAINER="verl"
N_SUBS=128
WORKERS=1
LOG_INTERVAL=10000

export HOME=/mnt/models
export HF_HOME=/mnt/models/huggingface_cache
export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
export XDG_CACHE_HOME=/mnt/models/.cache
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

mkdir -p "$CACHE_DIR" "$LOG_BASE"

# Step 1: 在本节点创建shard_links（从NFS上的sample_result.json读取文件列表）
echo "[Node1] 创建shard_links..."
docker cp "$DATA_CONVERT_DIR/scripts/prep_shards.py" "$CONTAINER:/tmp/prep_shards.py"
docker exec -w "$MINDSPEED_DIR" "$CONTAINER" bash -c "
    source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\$LD_LIBRARY_PATH
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate ms
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python3 /tmp/prep_shards.py '$SAMPLE_OUTPUT' '$CACHE_DIR'
" 2>&1

echo "[Node1] shard_links创建完成"

# Step 2: fineweb-edu shard_001
FW_BIN="${FW_OUTPUT}/shard_001_text_document.bin"
if [ ! -f "$FW_BIN" ] || [ ! -s "$FW_BIN" ]; then
    echo "[Node1] fineweb-edu/shard_001 开始..."
    T0=$(date +%s)
    docker exec -w "$MINDSPEED_DIR" "$CONTAINER" bash -c "
        source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\$LD_LIBRARY_PATH
        source /root/miniconda3/etc/profile.d/conda.sh
        conda activate ms
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        export HOME=/mnt/models
        export HF_HOME=/mnt/models/huggingface_cache
        export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
        export XDG_CACHE_HOME=/mnt/models/.cache
        export TMPDIR=$CACHE_DIR
        python3 ./preprocess_data.py \
            --input '$CACHE_DIR/shard_links/fineweb-edu/shard_001' \
            --tokenizer-name-or-path '$TOKENIZER_PATH' \
            --tokenizer-type PretrainedFromHF \
            --handler-name GeneralPretrainHandler \
            --output-prefix '$FW_OUTPUT/shard_001' \
            --json-keys text \
            --cache-dir '$CACHE_DIR' \
            --append-eod \
            --workers $WORKERS \
            --n-subs $N_SUBS \
            --log-interval $LOG_INTERVAL
    " >> "$LOG_BASE/node1_fineweb_shard001.log" 2>&1
    T1=$(date +%s)
    echo "[Node1] fineweb-edu/shard_001 完成 ($((T1-T0))秒)"
else
    echo "[Node1] fineweb-edu/shard_001 已存在，跳过"
fi

# 清理缓存
rm -rf "$CACHE_DIR"/*.arrow "$CACHE_DIR"/*.lock 2>/dev/null || true
find "$HF_HOME/datasets" -name "*.arrow" -delete 2>/dev/null || true
find "$HF_HOME/datasets" -name "*.lock" -delete 2>/dev/null || true
echo "[Node1] fineweb-edu缓存已清理"

# Step 3: CCI4 shard_001
CCI_BIN="${CCI_OUTPUT}/shard_001_text_document.bin"
if [ ! -f "$CCI_BIN" ] || [ ! -s "$CCI_BIN" ]; then
    echo "[Node1] cci4-zh-cc/shard_001 开始..."
    T0=$(date +%s)
    docker exec -w "$MINDSPEED_DIR" "$CONTAINER" bash -c "
        source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\$LD_LIBRARY_PATH
        source /root/miniconda3/etc/profile.d/conda.sh
        conda activate ms
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        export HOME=/mnt/models
        export HF_HOME=/mnt/models/huggingface_cache
        export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
        export XDG_CACHE_HOME=/mnt/models/.cache
        export TMPDIR=$CACHE_DIR
        python3 ./preprocess_data.py \
            --input '$CACHE_DIR/shard_links/cci4-zh-cc/shard_001' \
            --tokenizer-name-or-path '$TOKENIZER_PATH' \
            --tokenizer-type PretrainedFromHF \
            --handler-name GeneralPretrainHandler \
            --output-prefix '$CCI_OUTPUT/shard_001' \
            --json-keys text \
            --cache-dir '$CACHE_DIR' \
            --append-eod \
            --workers $WORKERS \
            --n-subs $N_SUBS \
            --log-interval $LOG_INTERVAL
    " >> "$LOG_BASE/node1_cci4_shard001.log" 2>&1
    T1=$(date +%s)
    echo "[Node1] cci4-zh-cc/shard_001 完成 ($((T1-T0))秒)"
else
    echo "[Node1] cci4-zh-cc/shard_001 已存在，跳过"
fi

# 清理
rm -rf "$CACHE_DIR"/*.arrow "$CACHE_DIR"/*.lock 2>/dev/null || true
find "$HF_HOME/datasets" -name "*.arrow" -delete 2>/dev/null || true
find "$HF_HOME/datasets" -name "*.lock" -delete 2>/dev/null || true

echo "NODE1_DONE $(date +%s)"
