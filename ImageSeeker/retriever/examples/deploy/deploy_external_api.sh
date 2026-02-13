#!/bin/bash

# =================================================================
# 多租户(Multi-Tenant) 多模态检索服务启动脚本
# 支持动态切换用户索引，自动发现用户目录
# =================================================================

echo "=== 启动多租户多模态检索服务 (Multi-Tenant Mode) ==="

# ============================================================
# 1. 认证配置 (保持不变)
# ============================================================
# AndesGPT API: 设置 ANDES_AK 和 ANDES_SK 环境变量
# export ANDES_AK="your-ak-here"
# export ANDES_SK="your-sk-here"

# ============================================================
# 2. 路径模板配置 (核心修改点)
# ============================================================
# 【重要修改】：这里不再指向具体的 .faiss 文件，而是使用 {user_id} 占位符。
# 系统启动时会：
#   1. 解析此路径，找到 {user_id} 上一级的目录
#   2. 扫描该目录下的子文件夹，自动加载第一个有效的用户作为默认用户
#   3. 当调用 /switch_user 接口时，将 {user_id} 替换为请求的ID来加载新文件
#
# 路径格式示例: .../{user_id}/{user_id}.faiss

# Detect script directory and set relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
RETRIEVER_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# FAISS index template (relative path)
# For external API deployment, you may use a different result directory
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

# ============================================================
# 3. 启动服务
# ============================================================
# --deploy_faiss_index_path: 传入带有 {user_id} 的模板
# --deploy_metadata_path:    传入 AUTO (由内部逻辑自动处理)
# 限制底层 C++ 库（FAISS/NumPy）只使用单线程
# 让上层的 Python ThreadPoolExecutor 负责并发
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -m src.deploy.run \
    --external_emb_api_url "https://andesgpt-gateway.oppoer.me/embedding/v1" \
    --external_emb_model_name "doubao-embedding-vision" \
    --deploy_faiss_index_path "$FAISS_INDEX_TEMPLATE" \
    --deploy_metadata_path "$METADATA_PLACEHOLDER" \
    --host "0.0.0.0" \
    --port 51280 \
    --max_concurrent_requests 64 \
    --faiss_device cpu

# ============================================================
# API 使用说明 (更新)
# ============================================================

# 1. [管理] 切换用户 (新增)
# curl -X POST http://localhost:51280/switch_user \
#   -H "Content-Type: application/json" \
#   -d '{"user_id": "64684255@N00-demo"}'
#
# * 成功: 返回 200 OK 和 {"status": "success", ...}
# * 失败: 返回 404 Not Found (如果文件不存在)

# 2. [检索] 执行搜索 (接口不变，但依赖当前切换的用户)
# curl -X POST http://localhost:51280/search \
#   -H "Content-Type: application/json" \
#   -d '{
#     "query": [{"type": "text", "content": "a person smiling"}],
#     "top_k": 5
#   }'

# 3. [监控] 查看当前用户统计
# curl http://localhost:51280/corpus_stats