#!/bin/bash

# ==============================================================================
# Example: Server Encode with External API
# ==============================================================================
# This is an example script. Please update paths according to your environment.
#
# Recommended: Use the convenient build script instead:
#   bash ../../scripts/build_retriever_index.sh
# ==============================================================================

# Detect script directory and set relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
RETRIEVER_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 设置基本参数 (相对路径示例)
IMAGE_FOLDER="${RETRIEVER_ROOT}/../DISBench/user_images"
OUTPUT_DIR="${RETRIEVER_ROOT}/results/retriever_faiss_corpus/external_api"

# If you want to use custom paths, uncomment and modify:
# IMAGE_FOLDER="/path/to/your/images"
# OUTPUT_DIR="/path/to/your/output"

# ============================================================
# 【新增】命令行参数处理逻辑
# ============================================================
# 判断是否有命令行参数传入
USER_ID_ARGS=""
if [ "$#" -gt 0 ]; then
    # 如果有参数 (例如: ./script.sh user1 user2)
    # 构造 Python 脚本需要的参数格式: --user_ids user1 user2
    USER_ID_ARGS="--user_ids $@"
    echo ">>> 检测到指定用户，将只处理: $@"
else
    # 如果没有参数 (例如: ./script.sh)
    echo ">>> 未指定用户，将处理全部用户"
fi
# ============================================================

# API 配置
API_URL="https://andesgpt-gateway.oppoer.me/embedding/v1"
MODEL_NAME="doubao-embedding-vision"
# export ANDES_AK="your-ak-here"
# export ANDES_SK="your-sk-here"

# 图片处理参数
MAX_PIXELS=36000000
MAX_FILE_SIZE_MB=10.0
MAX_CONCURRENT=10
BUFFER_SIZE=100
RUN_MODE="normal"

echo "=== Server Encode 示例 ==="
echo "图片文件夹: $IMAGE_FOLDER"
echo "输出目录: $OUTPUT_DIR"
echo "运行模式: $RUN_MODE"
echo ""

# 根据运行模式执行
if [ "$RUN_MODE" = "test" ]; then
    echo "=== 测试模式 ==="
    
    cd "$RETRIEVER_ROOT" && \
    python -m src.driver.server_encode \
        --image_folder "$IMAGE_FOLDER" \
        --output_dir "${OUTPUT_DIR}_test" \
        --test_mode \
        --embedding_dim 1024 \
        --buffer_size $BUFFER_SIZE \
        --max_concurrent $MAX_CONCURRENT \
        --max_pixels $MAX_PIXELS \
        --max_file_size_mb $MAX_FILE_SIZE_MB \
        --build_faiss_index \
        --faiss_index_type flat \
        $USER_ID_ARGS  # <--- 【修改】在这里添加参数变量
    
    echo ""
    echo "测试模式完成！"
    
elif [ "$RUN_MODE" = "normal" ]; then
    echo "=== 正常模式 ==="
    
    # 确保进入正确的目录 (根据你的脚本逻辑，这里可能需要 cd 到项目根目录)
    # cd /home/notebook/code/group/deepsearch/dylan/DeepImageSearch-Dev/MultiModalRetrieval && \
    
    python -m src.driver.server_encode \
        --image_folder "$IMAGE_FOLDER" \
        --output_dir "$OUTPUT_DIR" \
        --api_url "$API_URL" \
        --model_name "$MODEL_NAME" \
        --buffer_size $BUFFER_SIZE \
        --max_concurrent $MAX_CONCURRENT \
        --max_pixels $MAX_PIXELS \
        --max_file_size_mb $MAX_FILE_SIZE_MB \
        --max_retries 3 \
        --build_faiss_index \
        --faiss_index_type flat \
        $USER_ID_ARGS  # <--- 【修改】在这里添加参数变量
    
    echo ""
    echo "正常模式完成！检查输出目录: $OUTPUT_DIR"
    
else
    echo "错误: 无效的运行模式"
    exit 1
fi