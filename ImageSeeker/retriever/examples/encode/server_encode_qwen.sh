#!/bin/bash

# ============================================================
# Example: Server Encode with Qwen Model
# ============================================================
# This is an example script showing how to encode images using
# a vLLM-based embedding API and build FAISS indices.
#
# IMPORTANT: Update the paths below to match your environment!
#
# For a more convenient way to build indices, use:
#   bash ../../scripts/build_retriever_index.sh
#
# ============================================================

# ============================================================
# 1. 路径与任务配置
# ============================================================

# Detect script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
RETRIEVER_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 图片源目录 (相对路径示例 - 修改为你的实际路径)
# 示例: 使用 DISBench 数据集
IMAGE_FOLDER="${RETRIEVER_ROOT}/../DISBench/user_images"

# 如果你有自定义的图片目录，取消注释并修改下面这行:
# IMAGE_FOLDER="/path/to/your/images"

# 基础输出目录 (相对路径)
BASE_DIR="${RETRIEVER_ROOT}/results/retriever_faiss_corpus"

# 如果你想使用绝对路径，取消注释并修改下面这行:
# BASE_DIR="/path/to/your/output/directory"

# 【关键修改】在此变量中指定最后的文件夹名（模板字符串）
# 每次实验修改这个变量即可，脚本会自动拼接到 BASE_DIR 后面
TASK_NAME="qwen3_vl_embedding_8b"

# 最终输出路径 (自动拼接)
OUTPUT_DIR="${BASE_DIR}/${TASK_NAME}"

# ============================================================
# 2. 本地 API 配置 (适配 Qwen/vLLM)
# ============================================================
API_URL="http://localhost:51250/v1/embeddings"
MODEL_NAME="Qwen/Qwen3-VL-Embedding-8B"  # 需与 vLLM 启动时的 --served-model-name 一致
API_KEY="EMPTY"                  # 本地部署通常不需要 Key，但在 Header 中不能为空

# ============================================================
# 3. 性能参数 (沿用原设定)
# ============================================================
MAX_PIXELS=36000000       # 原设定: 3600万像素
MAX_FILE_SIZE_MB=10.0     # 原设定: 10MB
MAX_CONCURRENT=64          # 原设定: 3 (并发数)
BUFFER_SIZE=100           # 原设定: 100

# ============================================================
# 4. 命令行参数处理 (用户过滤器)
# ============================================================
# 用法: ./run.sh [user1 user2 ...]
USER_ID_ARGS=""
if [ "$#" -gt 0 ]; then
    USER_ID_ARGS="--user_ids $@"
    echo ">>> [过滤器] 检测到指定用户，将只处理: $@"
else
    echo ">>> [过滤器] 未指定用户，将扫描处理全部用户"
fi

# ============================================================
# 5. 执行逻辑
# ============================================================

echo "=== Server Encode 任务启动 ==="
echo "任务名称: $TASK_NAME"
echo "图片来源: $IMAGE_FOLDER"
echo "输出目录: $OUTPUT_DIR"
echo "API 地址: $API_URL"
echo "并发配置: $MAX_CONCURRENT (Buffer: $BUFFER_SIZE)"
echo "-----------------------------------"

# 确保输出目录存在
mkdir -p "$OUTPUT_DIR"

# 确保切换到项目根目录 (如果脚本不在根目录，请取消注释并修改下面这行)
# cd /home/notebook/code/group/deepsearch/dylan/DeepImageSearch-Dev/MultiModalRetrieval

# 启动 Python 脚本
python -m src.driver.server_encode \
    --image_folder "$IMAGE_FOLDER" \
    --output_dir "$OUTPUT_DIR" \
    --api_url "$API_URL" \
    --model_name "$MODEL_NAME" \
    --api_key "$API_KEY" \
    --buffer_size $BUFFER_SIZE \
    --max_concurrent $MAX_CONCURRENT \
    --max_pixels $MAX_PIXELS \
    --max_file_size_mb $MAX_FILE_SIZE_MB \
    --max_retries 3 \
    --build_faiss_index \
    --faiss_index_type flat \
    $USER_ID_ARGS

echo ""
echo "=== 任务完成 ==="
echo "结果已保存至: $OUTPUT_DIR"