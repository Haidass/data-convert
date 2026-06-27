#!/bin/bash
# 多机一键启动脚本
#
# 用法:
#   bash scripts/launch_multi_node.sh \
#     --profile config/profiles/minicpm-dclm-edu.yaml \
#     --nodes config/nodes.yaml \
#     --dashboard
#
# 说明:
#   主节点运行此脚本，通过SSH在各工作节点上启动转换进程
#   主节点负责shard分配、健康检查、故障转移
#   各工作节点独立运行multiprocessing并行转换
#   通过共享NFS上的.done/.running文件协调状态

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# 默认参数
PROFILE=""
NODES_CONFIG=""
DASHBOARD=false
PYTHON="${PYTHON:-python3}"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --profile) PROFILE="$2"; shift 2;;
        --nodes) NODES_CONFIG="$2"; shift 2;;
        --dashboard) DASHBOARD=true; shift;;
        --python) PYTHON="$2"; shift 2;;
        --help|-h)
            echo "用法: bash launch_multi_node.sh --profile <yaml> --nodes <yaml> [--dashboard]"
            echo ""
            echo "参数:"
            echo "  --profile   转换profile YAML文件路径"
            echo "  --nodes     节点配置YAML文件路径"
            echo "  --dashboard 启用实时看板"
            echo "  --python    Python解释器路径 (默认: python3)"
            exit 0
            ;;
        *) echo "未知参数: $1"; exit 1;;
    esac
done

if [ -z "$PROFILE" ] || [ -z "$NODES_CONFIG" ]; then
    echo "错误: 必须指定 --profile 和 --nodes"
    exit 1
fi

echo "============================================"
echo "多机数据转换启动"
echo "============================================"
echo "Profile: $PROFILE"
echo "Nodes:   $NODES_CONFIG"
echo "Dashboard: $DASHBOARD"
echo "============================================"
echo ""

# 检查各节点连通性
echo "[1/3] 检查节点连通性..."
NODES=$(python3 -c "
import yaml, sys
with open('$NODES_CONFIG') as f:
    cfg = yaml.safe_load(f)
for n in cfg.get('nodes', []):
    print(f\"{n['user']}@{n['host']} {n.get('workdir', '')}\")
" 2>/dev/null || echo "")

if [ -z "$NODES" ]; then
    echo "错误: 无法解析节点配置或配置为空"
    exit 1
fi

ALIVE_NODES=()
for node_line in $NODES; do
    HOST=$(echo "$node_line" | cut -d'@' -f2)
    echo -n "  $HOST: "
    if ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$node_line" "echo ok" >/dev/null 2>&1; then
        echo "✓ 可达"
        ALIVE_NODES+=("$node_line")
    else
        echo "✗ 不可达 (跳过)"
    fi
done

if [ ${#ALIVE_NODES[@]} -eq 0 ]; then
    echo "错误: 没有可达的节点"
    exit 1
fi

echo "可达节点: ${#ALIVE_NODES[@]}"

# 确保各节点有代码和依赖
echo ""
echo "[2/3] 检查各节点环境..."
for node in "${ALIVE_NODES[@]}"; do
    HOST=$(echo "$node" | cut -d'@' -f2)
    WORKDIR=$(echo "$node" | awk '{print $2}')
    echo -n "  $HOST: "
    ssh -o ConnectTimeout=5 "$node" "
        test -d '$WORKDIR/src' && \
        test -f /mnt/models/CODE/MindSpeed-LLM-v2.3.0/preprocess_data.py && \
        echo '环境就绪' || echo '环境缺失'
    " 2>/dev/null || echo "检查失败"
done

# 启动编排
echo ""
echo "[3/3] 启动多机编排..."
cd "$PROJECT_DIR"

DASHBOARD_FLAG=""
if [ "$DASHBOARD" = true ]; then
    DASHBOARD_FLAG="--dashboard"
fi

exec $PYTHON scripts/convert.py \
    --profile "$PROFILE" \
    --multi-node \
    --nodes-config "$NODES_CONFIG" \
    $DASHBOARD_FLAG
