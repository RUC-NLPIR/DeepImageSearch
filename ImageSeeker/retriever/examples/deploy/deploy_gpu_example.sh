#!/bin/bash

# ============================================================================
# 多模态检索服务GPU部署脚本
# ============================================================================
# 此脚本整合了多种部署方式的配置选项：
# - 默认: GPU (CUDA) 部署
# - 可选: CPU部署、自动设备检测、多GPU部署、离线模式等
# 
# 使用方法:
#   1. 修改下方的模型和索引路径
#   2. 根据需要调整配置参数或参考注释示例
#   3. 运行: bash deploy_gpu_example.sh
# ============================================================================

echo "=== 启动GPU部署的多模态检索服务 ==="

# ----------------------------------------------------------------------------
# 基础配置
# ----------------------------------------------------------------------------
# 设置模型和索引路径（请根据实际情况修改）
MODEL_PATH="OpenSearch-AI/Ops-MM-embedding-v1-7B"
FAISS_INDEX_PATH="./output/corpus/PIPA_image.faiss"
METADATA_PATH="./configs/PIPA_image.jsonl"

# ----------------------------------------------------------------------------
# GPU配置（默认）
# ----------------------------------------------------------------------------
# 设置使用的GPU设备编号（可以根据需要修改）
indices="0"
num_indices=$(echo $indices | wc -w)

# 清理GPU缓存标记文件（可选）
for ii in $indices; do echo clear > /home/oppoer/.cfile${ii}; done

# 设置CUDA可见设备
export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')

# ----------------------------------------------------------------------------
# 启动服务（默认GPU配置）
# ----------------------------------------------------------------------------
# 本地GPU模式说明：
# - 系统自动进入"模式二：本地GPU批量编码与并发检索模式"
# - 实现任务分流：embedding输入零延迟，query输入批量编码
# - 使用GPU批量编码和CPU并发检索，资源利用最大化
# 
# 模式二专用参数（可选，已有合理默认值）：
# --gpu_batch_size 64            # GPU批量编码大小（默认64）
# --gpu_batch_timeout 0.01       # GPU批量超时时间/秒（默认0.01）
# --search_thread_pool_size 32   # 检索线程池大小（默认32）
# --faiss_device auto            # FAISS索引设备（默认auto）
# ----------------------------------------------------------------------------
python -m src.deploy.run \
    --model_name_or_path "$MODEL_PATH" \
    --pooling "last" \
    --dtype bfloat16 \
    --bf16 \
    --device cuda \
    --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
    --deploy_metadata_path "$METADATA_PATH" \
    --append_eos_token \
    --host "0.0.0.0" \
    --port 8000

# 清理GPU缓存标记文件（可选）
for ii in $indices; do echo >/home/oppoer/.cfile${ii}; done

echo "=== GPU部署服务已启动 ==="

# ============================================================================
# 其他部署配置示例
# ============================================================================

# ----------------------------------------------------------------------------
# 示例1: CPU部署
# ----------------------------------------------------------------------------
# 适用于没有GPU或需要在CPU上运行的场景
# 
# 使用方法: 注释掉上面的GPU配置部分，取消注释下面的代码
#
# echo "=== 启动CPU部署的多模态检索服务 ==="
# 
# # 强制使用CPU
# export CUDA_VISIBLE_DEVICES=""
# 
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device cpu \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000
# 
# echo "=== CPU部署服务已启动 ==="

# ----------------------------------------------------------------------------
# 示例2: 自动设备检测部署
# ----------------------------------------------------------------------------
# 自动检测可用的设备（GPU或CPU）并选择最佳配置
# 
# 使用方法: 注释掉上面的GPU配置部分，取消注释下面的代码
#
# echo "=== 启动自动设备检测的多模态检索服务 ==="
# 
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device auto \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000
# 
# echo "=== 自动设备检测部署服务已启动 ==="

# ----------------------------------------------------------------------------
# 示例3: 多GPU部署
# ----------------------------------------------------------------------------
# 使用多个GPU进行部署
# 
# 使用方法: 修改indices变量指定多个GPU，例如 indices="0 1 2 3"
#
# indices="0 1 2 3"  # 使用GPU 0, 1, 2, 3
# num_indices=$(echo $indices | wc -w)
# for ii in $indices; do echo clear > /home/oppoer/.cfile${ii}; done
# export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
# 
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device cuda \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000
# 
# for ii in $indices; do echo >/home/oppoer/.cfile${ii}; done

# ----------------------------------------------------------------------------
# 示例4: 离线模式部署
# ----------------------------------------------------------------------------
# 在无法访问Hugging Face Hub的环境中使用本地缓存的模型
# 
# 使用方法: 取消注释离线模式环境变量
#
# echo "=== 启动离线模式GPU部署 ==="
# 
# indices="0"
# num_indices=$(echo $indices | wc -w)
# for ii in $indices; do echo clear > /home/oppoer/.cfile${ii}; done
# export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
# 
# # 设置离线模式环境变量
# HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 \
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device cuda \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000
# 
# for ii in $indices; do echo >/home/oppoer/.cfile${ii}; done
# echo "=== 离线模式部署服务已启动 ==="

# ----------------------------------------------------------------------------
# 示例5: 使用example_corpus示例数据
# ----------------------------------------------------------------------------
# 使用较小的示例数据集进行测试
# 
# 使用方法: 修改FAISS_INDEX_PATH和METADATA_PATH为示例数据路径
#
# FAISS_INDEX_PATH="./output/corpus/vl_example_encode_corpus.faiss"
# METADATA_PATH="./configs/example_corpus.jsonl"
# 
# indices="0"
# export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
# 
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device cuda \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000

# ----------------------------------------------------------------------------
# 示例6: 使用自定义批量编码参数优化性能
# ----------------------------------------------------------------------------
# 针对高吞吐量场景，调整批量编码和检索线程池参数
# 
# 使用方法: 注释掉上面的GPU配置部分，取消注释下面的代码
#
# echo "=== 启动高吞吐量优化的GPU部署 ==="
# 
# indices="0"
# export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
# 
# python -m src.deploy.run \
#     --model_name_or_path "$MODEL_PATH" \
#     --pooling "last" \
#     --dtype bfloat16 \
#     --bf16 \
#     --device cuda \
#     --deploy_faiss_index_path "$FAISS_INDEX_PATH" \
#     --deploy_metadata_path "$METADATA_PATH" \
#     --append_eos_token \
#     --host "0.0.0.0" \
#     --port 8000 \
#     --gpu_batch_size 128 \
#     --gpu_batch_timeout 0.02 \
#     --search_thread_pool_size 64 \
#     --faiss_device gpu
# 
# echo "=== 高吞吐量部署服务已启动 ==="

# ============================================================================
# 参数说明
# ============================================================================
# --model_name_or_path: 模型路径或HuggingFace模型ID
# --pooling: 池化方式，通常使用 "last"
# --dtype: 数据类型，建议使用 bfloat16
# --bf16: 启用bfloat16精度
# --device: 设备类型 (cuda/cpu/auto)
# --deploy_faiss_index_path: FAISS索引文件路径
# --deploy_metadata_path: 元数据JSONL文件路径
# --append_eos_token: 在输入末尾添加EOS token
# --host: 服务监听地址
# --port: 服务监听端口
# 
# 本地GPU批量编码模式高级参数（可选）：
# --gpu_batch_size: GPU批量编码大小（默认64）
# --gpu_batch_timeout: GPU批量超时时间/秒（默认0.01）
# --search_thread_pool_size: 检索线程池大小（默认32）
# --faiss_device: FAISS索引设备 (cpu/gpu/auto，默认auto)
# ============================================================================

