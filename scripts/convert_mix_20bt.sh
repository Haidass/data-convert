#!/bin/bash
###############################################################################
# 混合数据转换脚本: fineweb-edu(10B) + CCI4_zh_cc(10B) = 20B tokens
# 双节点: 110.129.0.16 (gpu-server-02) + 110.129.0.7 (gpu-server-06)
# 输出: /mnt/models/DATA_BIN/CPM/{fineweb-edu-10BT,cci4-zh-cc-10BT}/
#
# 用法:
#   bash convert_mix_20bt.sh              # 交互式: 采样->确认->转换
#   bash convert_mix_20bt.sh --skip-sample # 跳过采样直接转换
#   bash convert_mix_20bt.sh --sample-only # 仅采样
###############################################################################

set -euo pipefail

# ==================== 配置区 ====================
MINDSPEED_DIR="/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
DATA_CONVERT_DIR="/mnt/models/CODE/data-convert"
TOKENIZER_PATH="/mnt/models/MODELS/MiniCPM"

# 数据源
FW_INPUT="/mnt/models/DATA_INIT/fineweb-edu/sample/10BT"
CCI_INPUT="/mnt/models/DATA_INIT/CCI4_zh_cc"

# 输出
OUTPUT_BASE="/mnt/models/DATA_BIN/CPM"
FW_OUTPUT="${OUTPUT_BASE}/fineweb-edu-10BT"
CCI_OUTPUT="${OUTPUT_BASE}/cci4-zh-cc-10BT"

# 节点
NODE0="110.129.0.16"   # 本机 (gpu-server-02)
NODE1="110.129.0.7"    # 远程 (gpu-server-06)
NODE0_USER="root"
NODE1_USER="root"

# 并行参数 (每节点256核, 每次跑1个shard)
N_SUBS=128
WORKERS=1
LOG_INTERVAL=10000

# 缓存 (各节点本地SSD)
CACHE_DIR="/mnt/data1/tmp-mix-20bt"

# 日志
LOG_BASE="/mnt/data1/logs/mix-20bt"

# Docker容器名
CONTAINER="verl"

# 采样
SAMPLE_COUNT=1000
SAMPLE_OUTPUT="/tmp/sample_result.json"

# ==================== 环境初始化 ====================
export HOME=/mnt/models
export HF_HOME=/mnt/models/huggingface_cache
export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
export XDG_CACHE_HOME=/mnt/models/.cache
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# Docker内环境激活命令
DOCKER_ENV="source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && \
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\$LD_LIBRARY_PATH && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate ms && \
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && \
export HOME=/mnt/models && \
export HF_HOME=/mnt/models/huggingface_cache && \
export HF_DATASETS_CACHE=/mnt/models/huggingface_cache && \
export XDG_CACHE_HOME=/mnt/models/.cache && \
export TMPDIR=${CACHE_DIR}"

# ==================== 工具函数 ====================
log() { echo "[$(date '+%H:%M:%S')] $*"; }

err() { echo "[ERROR] $*" >&2; exit 1; }

check_node() {
    local host=$1 user=$2 name=$3
    log "检查节点 ${name} (${host})..."
    if ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no "${user}@${host}" "echo ok" >/dev/null 2>&1; then
        log "  ${name}: 可达"
        # 检查Docker容器
        local container_status=$(ssh -o ConnectTimeout=5 "${user}@${host}" "docker inspect -f '{{.State.Running}}' ${CONTAINER} 2>/dev/null" 2>/dev/null || echo "false")
        if [ "$container_status" = "true" ]; then
            log "  ${name}: Docker容器 ${CONTAINER} 运行中"
        else
            log "  ${name}: 启动Docker容器 ${CONTAINER}..."
            ssh -o ConnectTimeout=10 "${user}@${host}" "docker start ${CONTAINER}" 2>/dev/null
            sleep 2
        fi
        # 检查NFS挂载
        ssh -o ConnectTimeout=5 "${user}@${host}" "ls /mnt/models/CODE/MindSpeed-LLM-v2.3.0/preprocess_data.py" >/dev/null 2>&1 || err "${name}: NFS /mnt/models 不可达"
        log "  ${name}: NFS /mnt/models 可达"
    else
        err "节点 ${name} (${host}) 不可达"
    fi
}

# ==================== Phase 1: 采样预览 ====================
do_sampling() {
    log "=========================================="
    log "Phase 1: 采样预览"
    log "=========================================="

    mkdir -p /tmp/data-convert-samples

    # 拷贝采样脚本到容器
    docker cp "${DATA_CONVERT_DIR}/scripts/sample_and_report.py" "${CONTAINER}:/tmp/sample_and_report.py"

    # 在容器内运行采样
    log "在Docker容器内采样 (可能需要1-2分钟)..."
    docker exec -w "${MINDSPEED_DIR}" "${CONTAINER}" bash -c "
        ${DOCKER_ENV}
        export SAMPLE_COUNT=${SAMPLE_COUNT}
        export SAMPLE_OUTPUT=${SAMPLE_OUTPUT}
        python3 /tmp/sample_and_report.py 2>&1 | grep -v 'Warning\|warn\|deprecated\|Deprecat\|import\|Using\|pkg_res\|replaced\|transfer\|script\|backend\|torch\.\|*****'
    "

    # 读取结果
    if [ ! -f "${SAMPLE_OUTPUT}" ]; then
        err "采样结果文件未生成"
    fi

    log ""
    log "采样完成。结果: ${SAMPLE_OUTPUT}"
    log ""
    log "--- fineweb-edu ---"
    docker exec "${CONTAINER}" python3 -c "
import json
with open('${SAMPLE_OUTPUT}') as f: r=json.load(f)
a=r['analysis']['fineweb-edu']
print(f\"  文件数: {a['files']}\")
print(f\"  总tokens: {a['total_tokens_B']}B\")
print(f\"  平均tokens/条: {a['avg_tokens_per_row']}\")
print(f\"  P25/P75/P95: {a['p25']}/{a['p75']}/{a['p95']}\")
" 2>/dev/null

    log "--- CCI4_zh_cc ---"
    docker exec "${CONTAINER}" python3 -c "
import json
with open('${SAMPLE_OUTPUT}') as f: r=json.load(f)
a=r['analysis']['cci4_zh_cc']
print(f\"  文件数: {a['files']}\")
print(f\"  总大小: {a['total_size_GB']}GB\")
print(f\"  估算总tokens: {a['est_total_tokens_B']}B\")
print(f\"  10B需要: ~{a['files_for_10B']}个文件\")
print(f\"  平均tokens/条: {a['avg_tokens_per_row']}\")
" 2>/dev/null

    log ""
    log "--- 混合方案 ---"
    docker exec "${CONTAINER}" python3 -c "
import json
with open('${SAMPLE_OUTPUT}') as f: r=json.load(f)
p=r['mix_plan']
print(f\"  目标: {p['target_total_tokens_B']}B tokens (各10B, 50:50)\")
for name, ds in p['datasets'].items():
    print(f\"  {name}: {ds['file_count']}文件, ~{ds['est_tokens_B']}B tokens -> {ds['output_dir']}\")
    if 'subdir_distribution' in ds:
        print(f\"    子目录分配: {ds['subdir_distribution']}\")
" 2>/dev/null

    # 确认
    echo ""
    read -p "确认以上方案并开始转换? [y/N]: " CONFIRM
    if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
        log "用户取消，退出。"
        exit 0
    fi
}

# ==================== Phase 2: 准备shard ====================
prepare_shards() {
    log "=========================================="
    log "Phase 2: 准备shard目录"
    log "=========================================="

    # 读取mix_plan获取文件列表
    local plan_json="${SAMPLE_OUTPUT}"

    mkdir -p "${FW_OUTPUT}" "${CCI_OUTPUT}" "${CACHE_DIR}/shard_links" "${LOG_BASE}"

    # 在容器内生成shard目录（软链接）
    docker exec -w "${MINDSPEED_DIR}" "${CONTAINER}" bash -c "
        ${DOCKER_ENV}
        python3 << 'PYEOF'
import json, os, glob

with open('${SAMPLE_OUTPUT}') as f:
    plan = json.load(f)['mix_plan']

cache_base = '${CACHE_DIR}/shard_links'

# fineweb-edu shards
fw_files = plan['datasets']['fineweb-edu']['files']
for shard_name, shard_info in plan['shard_plan']['fineweb-edu'].items():
    shard_dir = os.path.join(cache_base, 'fineweb-edu', shard_name)
    os.makedirs(shard_dir, exist_ok=True)
    # 清理旧链接
    for old in glob.glob(os.path.join(shard_dir, '*')):
        os.remove(old)
    for fpath in shard_info['files']:
        os.symlink(fpath, os.path.join(shard_dir, os.path.basename(fpath)))
    n = len(glob.glob(os.path.join(shard_dir, '*')))
    print(f'  fineweb-edu/{shard_name}: {n} files -> {shard_info[\"node\"]}')

# CCI4 shards
cci_files = plan['datasets']['cci4_zh_cc']['files']
for shard_name, shard_info in plan['shard_plan']['cci4_zh_cc'].items():
    shard_dir = os.path.join(cache_base, 'cci4-zh-cc', shard_name)
    os.makedirs(shard_dir, exist_ok=True)
    for old in glob.glob(os.path.join(shard_dir, '*')):
        os.remove(old)
    for fpath in shard_info['files']:
        os.symlink(fpath, os.path.join(shard_dir, os.path.basename(fpath)))
    n = len(glob.glob(os.path.join(shard_dir, '*')))
    print(f'  cci4-zh-cc/{shard_name}: {n} files -> {shard_info[\"node\"]}')

print('SHARD_PREP_DONE')
PYEOF
    " 2>&1 | grep -E "files|DONE"

    # 写入mix_config到输出目录
    docker exec "${CONTAINER}" python3 -c "
import json
with open('${SAMPLE_OUTPUT}') as f:
    plan = json.load(f)['mix_plan']

# 写各数据集的mix_config
for name, ds in plan['datasets'].items():
    config = {
        'dataset': name,
        'ratio': ds['ratio'],
        'target_tokens_B': ds['target_tokens_B'],
        'est_tokens_B': ds['est_tokens_B'],
        'file_count': ds['file_count'],
        'source': ds['source'],
        'output_dir': ds['output_dir'],
        'tokenizer': '${TOKENIZER_PATH}',
        'n_subs': ${N_SUBS},
        'workers': ${WORKERS},
        'nodes': plan['nodes'],
        'shard_plan': plan['shard_plan'].get(name, {}),
        'created_at': __import__('datetime').datetime.now().isoformat(),
    }
    out_file = os.path.join(ds['output_dir'], 'mix_config.json')
    os.makedirs(ds['output_dir'], exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f'  写入: {out_file}')

# 写总manifest
manifest = {
    'name': 'fineweb-edu + CCI4_zh_cc 混合预训练数据',
    'target_total_tokens_B': plan['target_total_tokens_B'],
    'mix_ratio': '50:50',
    'datasets': {name: {'ratio': ds['ratio'], 'tokens_B': ds['target_tokens_B'],
                         'output_dir': ds['output_dir']}
                  for name, ds in plan['datasets'].items()},
    'nodes': plan['nodes'],
    'tokenizer': '${TOKENIZER_PATH}',
}
manifest_file = '${OUTPUT_BASE}/mix_manifest.json'
with open(manifest_file, 'w') as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print(f'  写入: {manifest_file}')
" 2>/dev/null

    log "Shard目录和配置文件准备完成"
}

# ==================== Phase 3: 启动转换 ====================
launch_conversion() {
    log "=========================================="
    log "Phase 3: 启动双节点转换"
    log "=========================================="

    # Node 0 (本机) 的转换函数
    run_node0() {
        local shard_dir="${CACHE_DIR}/shard_links"
        local total_start=$(date +%s)

        # fineweb-edu shard_000
        if [ ! -f "${FW_OUTPUT}/shard_000_text_document.bin" ] || [ ! -s "${FW_OUTPUT}/shard_000_text_document.bin" ]; then
            log "[Node0] fineweb-edu/shard_000 开始..."
            local t0=$(date +%s)
            docker exec -w "${MINDSPEED_DIR}" "${CONTAINER}" bash -c "
                ${DOCKER_ENV}
                python3 ./preprocess_data.py \
                    --input '${shard_dir}/fineweb-edu/shard_000' \
                    --tokenizer-name-or-path '${TOKENIZER_PATH}' \
                    --tokenizer-type PretrainedFromHF \
                    --handler-name GeneralPretrainHandler \
                    --output-prefix '${FW_OUTPUT}/shard_000' \
                    --json-keys text \
                    --cache-dir '${CACHE_DIR}' \
                    --append-eod \
                    --workers ${WORKERS} \
                    --n-subs ${N_SUBS} \
                    --log-interval ${LOG_INTERVAL} \
                    2>&1 | tail -5
            " >> "${LOG_BASE}/node0_fineweb_shard000.log" 2>&1
            log "[Node0] fineweb-edu/shard_000 完成 ($(( $(date +%s) - t0 ))秒)"
        else
            log "[Node0] fineweb-edu/shard_000 已存在，跳过"
        fi

        # 清理缓存
        rm -rf "${CACHE_DIR}"/*.arrow "${CACHE_DIR}"/*.lock 2>/dev/null
        find "${HF_HOME}/datasets" -name "*.arrow" -delete 2>/dev/null
        find "${HF_HOME}/datasets" -name "*.lock" -delete 2>/dev/null
        log "[Node0] 缓存已清理"

        # CCI4 shard_000
        if [ ! -f "${CCI_OUTPUT}/shard_000_text_document.bin" ] || [ ! -s "${CCI_OUTPUT}/shard_000_text_document.bin" ]; then
            log "[Node0] cci4-zh-cc/shard_000 开始..."
            local t0=$(date +%s)
            docker exec -w "${MINDSPEED_DIR}" "${CONTAINER}" bash -c "
                ${DOCKER_ENV}
                python3 ./preprocess_data.py \
                    --input '${shard_dir}/cci4-zh-cc/shard_000' \
                    --tokenizer-name-or-path '${TOKENIZER_PATH}' \
                    --tokenizer-type PretrainedFromHF \
                    --handler-name GeneralPretrainHandler \
                    --output-prefix '${CCI_OUTPUT}/shard_000' \
                    --json-keys text \
                    --cache-dir '${CACHE_DIR}' \
                    --append-eod \
                    --workers ${WORKERS} \
                    --n-subs ${N_SUBS} \
                    --log-interval ${LOG_INTERVAL} \
                    2>&1 | tail -5
            " >> "${LOG_BASE}/node0_cci4_shard000.log" 2>&1
            log "[Node0] cci4-zh-cc/shard_000 完成 ($(( $(date +%s) - t0 ))秒)"
        else
            log "[Node0] cci4-zh-cc/shard_000 已存在，跳过"
        fi

        # 清理缓存
        rm -rf "${CACHE_DIR}"/*.arrow "${CACHE_DIR}"/*.lock 2>/dev/null
        find "${HF_HOME}/datasets" -name "*.arrow" -delete 2>/dev/null
        find "${HF_HOME}/datasets" -name "*.lock" -delete 2>/dev/null

        echo "NODE0_DONE $(date +%s)"
    }

    # Node 1 (远程) 的转换命令
    local node1_script="
        export HOME=/mnt/models
        export HF_HOME=/mnt/models/huggingface_cache
        export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
        export XDG_CACHE_HOME=/mnt/models/.cache
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        CACHE_DIR='${CACHE_DIR}'
        LOG_BASE='${LOG_BASE}'
        mkdir -p \$CACHE_DIR \$LOG_BASE

        # fineweb-edu shard_001
        if [ ! -f '${FW_OUTPUT}/shard_001_text_document.bin' ] || [ ! -s '${FW_OUTPUT}/shard_001_text_document.bin' ]; then
            echo '[Node1] fineweb-edu/shard_001 开始...'
            T0=\$(date +%s)
            docker exec -w '${MINDSPEED_DIR}' '${CONTAINER}' bash -c \"
                source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
                export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\\\$LD_LIBRARY_PATH
                source /root/miniconda3/etc/profile.d/conda.sh
                conda activate ms
                export TORCH_DEVICE_BACKEND_AUTOLOAD=0
                export HOME=/mnt/models
                export HF_HOME=/mnt/models/huggingface_cache
                export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
                export XDG_CACHE_HOME=/mnt/models/.cache
                export TMPDIR=\$CACHE_DIR
                python3 ./preprocess_data.py \
                    --input '\$CACHE_DIR/shard_links/fineweb-edu/shard_001' \
                    --tokenizer-name-or-path '${TOKENIZER_PATH}' \
                    --tokenizer-type PretrainedFromHF \
                    --handler-name GeneralPretrainHandler \
                    --output-prefix '${FW_OUTPUT}/shard_001' \
                    --json-keys text \
                    --cache-dir '\$CACHE_DIR' \
                    --append-eod \
                    --workers ${WORKERS} \
                    --n-subs ${N_SUBS} \
                    --log-interval ${LOG_INTERVAL} \
                    2>&1 | tail -5
            \" >> \$LOG_BASE/node1_fineweb_shard001.log 2>&1
            echo \"[Node1] fineweb-edu/shard_001 完成 (\$(date +%s)-\$T0 秒)\"
        else
            echo '[Node1] fineweb-edu/shard_001 已存在，跳过'
        fi

        # 清理缓存
        rm -rf \$CACHE_DIR/*.arrow \$CACHE_DIR/*.lock 2>/dev/null
        find \$HF_HOME/datasets -name '*.arrow' -delete 2>/dev/null
        find \$HF_HOME/datasets -name '*.lock' -delete 2>/dev/null

        # CCI4 shard_001
        if [ ! -f '${CCI_OUTPUT}/shard_001_text_document.bin' ] || [ ! -s '${CCI_OUTPUT}/shard_001_text_document.bin' ]; then
            echo '[Node1] cci4-zh-cc/shard_001 开始...'
            T0=\$(date +%s)
            docker exec -w '${MINDSPEED_DIR}' '${CONTAINER}' bash -c \"
                source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh
                export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:\\\$LD_LIBRARY_PATH
                source /root/miniconda3/etc/profile.d/conda.sh
                conda activate ms
                export TORCH_DEVICE_BACKEND_AUTOLOAD=0
                export HOME=/mnt/models
                export HF_HOME=/mnt/models/huggingface_cache
                export HF_DATASETS_CACHE=/mnt/models/huggingface_cache
                export XDG_CACHE_HOME=/mnt/models/.cache
                export TMPDIR=\$CACHE_DIR
                python3 ./preprocess_data.py \
                    --input '\$CACHE_DIR/shard_links/cci4-zh-cc/shard_001' \
                    --tokenizer-name-or-path '${TOKENIZER_PATH}' \
                    --tokenizer-type PretrainedFromHF \
                    --handler-name GeneralPretrainHandler \
                    --output-prefix '${CCI_OUTPUT}/shard_001' \
                    --json-keys text \
                    --cache-dir '\$CACHE_DIR' \
                    --append-eod \
                    --workers ${WORKERS} \
                    --n-subs ${N_SUBS} \
                    --log-interval ${LOG_INTERVAL} \
                    2>&1 | tail -5
            \" >> \$LOG_BASE/node1_cci4_shard001.log 2>&1
            echo \"[Node1] cci4-zh-cc/shard_001 完成 (\$(date +%s)-\$T0 秒)\"
        else
            echo '[Node1] cci4-zh-cc/shard_001 已存在，跳过'
        fi

        # 清理
        rm -rf \$CACHE_DIR/*.arrow \$CACHE_DIR/*.lock 2>/dev/null
        find \$HF_HOME/datasets -name '*.arrow' -delete 2>/dev/null
        find \$HF_HOME/datasets -name '*.lock' -delete 2>/dev/null

        echo 'NODE1_DONE \$(date +%s)'
    "

    # 启动Node1在后台
    log "启动Node1 (${NODE1}) 后台转换..."
    ssh -o StrictHostKeyChecking=no "${NODE1_USER}@${NODE1}" "${node1_script}" \
        >> "${LOG_BASE}/node1_overall.log" 2>&1 &
    NODE1_PID=$!
    log "Node1 PID: ${NODE1_PID}"

    # 同时启动Node0 (本机)
    log "启动Node0 (本机) 转换..."
    run_node0 >> "${LOG_BASE}/node0_overall.log" 2>&1 &
    NODE0_PID=$!
    log "Node0 PID: ${NODE0_PID}"

    # 等待两个节点完成
    log "等待两节点完成..."
    local total_start=$(date +%s)

    NODE0_FAIL=0
    NODE1_FAIL=0

    wait ${NODE0_PID} || NODE0_FAIL=1
    wait ${NODE1_PID} || NODE1_FAIL=1

    local total_time=$(( $(date +%s) - total_start ))

    log ""
    log "=========================================="
    log "转换完成!"
    log "=========================================="
    log "总耗时: ${total_time}秒 ($(( total_time / 60 ))分钟)"

    if [ ${NODE0_FAIL} -eq 0 ]; then
        log "Node0 (${NODE0}): 成功"
    else
        log "Node0 (${NODE0}): 失败 (查看 ${LOG_BASE}/node0_overall.log)"
    fi

    if [ ${NODE1_FAIL} -eq 0 ]; then
        log "Node1 (${NODE1}): 成功"
    else
        log "Node1 (${NODE1}): 失败 (查看 ${LOG_BASE}/node1_overall.log)"
    fi
}

# ==================== Phase 4: 验证和统计 ====================
verify_and_summarize() {
    log "=========================================="
    log "Phase 4: 验证和统计"
    log "=========================================="

    local total_bin_bytes=0
    local total_tokens=0

    for ds_name in "fineweb-edu-10BT:fineweb-edu" "cci4-zh-cc-10BT:cci4-zh-cc"; do
        ds_dir=$(echo "${ds_name}" | cut -d: -f1)
        ds_label=$(echo "${ds_name}" | cut -d: -f2)
        full_path="${OUTPUT_BASE}/${ds_dir}"

        log "--- ${ds_label} ---"

        local ds_bytes=0
        for bin_file in "${full_path}"/shard_*_text_document.bin; do
            if [ -f "${bin_file}" ] && [ -s "${bin_file}" ]; then
                size=$(stat -c%s "${bin_file}")
                tokens=$(( size / 4 ))
                size_gb=$(awk "BEGIN{printf \"%.1f\", ${size}/1024/1024/1024}")
                log "  $(basename ${bin_file}): ${size_gb}GB, $(awk "BEGIN{printf \"%.2f\", ${tokens}/1e9}")B tokens"
                ds_bytes=$(( ds_bytes + size ))
            fi
        done

        ds_tokens=$(( ds_bytes / 4 ))
        log "  小计: $(awk "BEGIN{printf \"%.1f\", ${ds_bytes}/1024/1024/1024}")GB, $(awk "BEGIN{printf \"%.2f\", ${ds_tokens}/1e9}")B tokens"
        total_bin_bytes=$(( total_bin_bytes + ds_bytes ))
        total_tokens=$(( total_tokens + ds_tokens ))
    done

    log ""
    log "=========================================="
    log "最终统计"
    log "=========================================="
    log "总bin大小: $(awk "BEGIN{printf \"%.1f\", ${total_bin_bytes}/1024/1024/1024}")GB"
    log "总tokens: $(awk "BEGIN{printf \"%.2f\", ${total_tokens}/1e9}")B"
    log "输出目录: ${OUTPUT_BASE}"
    log "清单文件: ${OUTPUT_BASE}/mix_manifest.json"
    log "各数据集配置: ${FW_OUTPUT}/mix_config.json, ${CCI_OUTPUT}/mix_config.json"
    log "日志目录: ${LOG_BASE}"
    log "=========================================="

    # 更新manifest
    docker exec "${CONTAINER}" python3 -c "
import json, os, glob
manifest_file = '${OUTPUT_BASE}/mix_manifest.json'
with open(manifest_file) as f:
    m = json.load(f)

for ds_name, ds_dir in [('fineweb-edu', 'fineweb-edu-10BT'), ('cci4_zh_cc', 'cci4-zh-cc-10BT')]:
    path = os.path.join('${OUTPUT_BASE}', ds_dir)
    bins = sorted(glob.glob(os.path.join(path, 'shard_*_text_document.bin')))
    total_bytes = sum(os.path.getsize(b) for b in bins)
    total_tokens = total_bytes // 4
    m['datasets'][ds_name]['actual_tokens_B'] = round(total_tokens / 1e9, 2)
    m['datasets'][ds_name]['actual_size_GB'] = round(total_bytes / (1024**3), 1)
    m['datasets'][ds_name]['shard_count'] = len(bins)

m['actual_total_tokens_B'] = round(sum(d.get('actual_tokens_B',0) for d in m['datasets'].values()), 2)
m['actual_total_size_GB'] = round(sum(d.get('actual_size_GB',0) for d in m['datasets'].values()), 1)

with open(manifest_file, 'w') as f:
    json.dump(m, f, indent=2, ensure_ascii=False)
print(f'Manifest updated: {manifest_file}')
print(f'Actual total: {m[\"actual_total_tokens_B\"]}B tokens, {m[\"actual_total_size_GB\"]}GB')
" 2>/dev/null

    log "Manifest已更新: ${OUTPUT_BASE}/mix_manifest.json"
}

# ==================== 主流程 ====================
main() {
    # 解析参数
    local skip_sample=false sample_only=false
    while [[ $# -gt 0 ]]; do
        case $1 in
            --skip-sample) skip_sample=true; shift;;
            --sample-only) sample_only=true; shift;;
            *) err "未知参数: $1";;
        esac
    done

    # 检查节点
    check_node "${NODE0}" "${NODE0_USER}" "Node0(本机)"
    check_node "${NODE1}" "${NODE1_USER}" "Node1"

    # 检查数据源
    [ -d "${FW_INPUT}" ] || err "fineweb-edu数据目录不存在: ${FW_INPUT}"
    [ -d "${CCI_INPUT}" ] || err "CCI4数据目录不存在: ${CCI_INPUT}"

    # 创建输出目录
    mkdir -p "${FW_OUTPUT}" "${CCI_OUTPUT}" "${LOG_BASE}" "${CACHE_DIR}"

    if [ "${sample_only}" = true ]; then
        do_sampling
        exit 0
    fi

    if [ "${skip_sample}" = false ]; then
        do_sampling
    fi

    prepare_shards
    launch_conversion
    verify_and_summarize
}

main "$@"
