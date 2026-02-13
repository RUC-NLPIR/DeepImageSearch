#!/bin/bash

# ==============================================================================
# Example: Deploy retriever with vLLM API
# ==============================================================================
# This is an example script. Please update paths according to your environment.
#
# Recommended: Use the main deployment script instead:
#   bash ../../scripts/deploy_vllm_retriever.sh -m Qwen/Qwen3-VL-Embedding-8B
# ==============================================================================

# Detect script directory and set relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
RETRIEVER_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# FAISS index template (relative path)
FAISS_INDEX_TEMPLATE="${RETRIEVER_ROOT}/results/retriever_faiss_corpus/qwen3_vl_embedding_8b/{user_id}/{user_id}.faiss"

# If you want to use a custom path, uncomment and modify:
# FAISS_INDEX_TEMPLATE="/path/to/your/faiss/indices/{user_id}/{user_id}.faiss"

# 关于 Metadata (元数据):
# 新版 Python 代码 (IndexManager) 会自动在 .faiss 文件的同级目录下寻找 metadata。
# 寻找顺序如下：
#   1. {user_id}_metadata.jsonl
#   2. metadata.jsonl
#   3. {user_id}.jsonl
# 因此，脚本中只需传递 "AUTO" 或任意占位符即可。
METADATA_PLACEHOLDER="AUTO"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

export EMB_API_KEY="EMPTY"

python -m src.deploy.run \
    --external_emb_api_url "http://localhost:51250/v1/embeddings" \
    --external_emb_model_name "Qwen/Qwen3-VL-Embedding-8B" \
    --deploy_faiss_index_path "$FAISS_INDEX_TEMPLATE" \
    --deploy_metadata_path "$METADATA_PLACEHOLDER" \
    --host "0.0.0.0" \
    --port 51251 \
    --max_concurrent_requests 64 \
    --faiss_device cpu

# curl -X POST "http://localhost:51251/global_user_search" \
#   -H "Content-Type: application/json" \
#   -d '{
#     "user_id": "7276266@N05",
#     "query": [
#       {"type": "text", "content": "搜索内容"}
#     ],
#     "top_k": 5
#   }'