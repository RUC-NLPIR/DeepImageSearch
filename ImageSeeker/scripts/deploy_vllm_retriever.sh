#!/bin/bash

# ---------------------------------------------------------
# 0. Source conda
# ---------------------------------------------------------

export PATH="$HOME/.local/bin:$PATH"

# fix dismatch between pip and python
source /opt/conda/etc/profile.d/conda.sh
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  conda deactivate
fi


# ---------------------------------------------------------
# 1. Configuration & Setup
# ---------------------------------------------------------
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -m, --model          Model name (default: Qwen/Qwen3-VL-Embedding-2B)"
    echo "  -v, --vllm-env       Conda environment name/path for vLLM"
    echo "  -r, --retriever-env  Conda environment name for Retriever"
    echo "  -g, --gpu            GPU device ID for CUDA_VISIBLE_DEVICES (default: 0)"
    echo "  -h, --help           Show this help message"
    exit 1
}

# Detect the project root (assuming script is in root/scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RETRIEVER_DIR="$PROJECT_ROOT/retriever"

# Default Values
MODEL_NAME="Qwen/Qwen3-VL-Embedding-2B"
VLLM_ENV="vllm_env"
RETRIEVER_ENV="image_seeker"
GPU="0"


# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -m|--model) MODEL_NAME="$2"; shift ;;
        -v|--vllm-env) VLLM_ENV="$2"; shift ;;
        -r|--retriever-env) RETRIEVER_ENV="$2"; shift ;;
        -g|--gpu) GPU="$2"; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done


# Derived Configuration
LOG_DIR="$PROJECT_ROOT/output/retriever_log"
MODEL_SAFE_NAME="${MODEL_NAME##*/}"  # Extract part after last /
MODEL_SAFE_NAME="${MODEL_SAFE_NAME,,}"  # Convert to lowercase
MODEL_SAFE_NAME="${MODEL_SAFE_NAME//-/_}"  # Replace hyphens with underscores

# FAISS index path (relative to retriever directory)
# Ensure you've built the indices first using: cd retriever && python -m src.driver.server_encode ...
# See README "Build the retriever index" section for details
FAISS_INDEX_TEMPLATE="$RETRIEVER_DIR/results/retriever_faiss_corpus/${MODEL_SAFE_NAME}/{user_id}/{user_id}.faiss"

declare -A VLLM_PORT_MAP=(
  ["Qwen/Qwen3-VL-Embedding-2B"]=51251
  ["Qwen/Qwen3-VL-Embedding-8B"]=51252
)
VLLM_PORT=${VLLM_PORT_MAP[$MODEL_NAME]}

declare -A RETRIEVER_PORT_MAP=(
  ["Qwen/Qwen3-VL-Embedding-2B"]=51281
  ["Qwen/Qwen3-VL-Embedding-8B"]=51282
)
RETRIEVER_PORT=${RETRIEVER_PORT_MAP[$MODEL_NAME]}

mkdir -p "$LOG_DIR"


# ---------------------------------------------------------
# 2. Start vLLM Instance
# ---------------------------------------------------------
echo "Starting vLLM $MODEL_NAME on Port $VLLM_PORT..."

# Run in a subshell to isolate the environment activation
(
    export CUDA_VISIBLE_DEVICES="$GPU"
    conda activate "$VLLM_ENV"

    exec python -u -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_NAME" --port "$VLLM_PORT" \
        --gpu-memory-utilization 0.9 --runner pooling --trust-remote-code
) > "$LOG_DIR/${MODEL_SAFE_NAME}_vllm.log" 2>&1 &


# ---------------------------------------------------------
# 3. Start Retriever API
# ---------------------------------------------------------
echo "Starting Retriever $MODEL_NAME on Port $RETRIEVER_PORT..."

# Run in a subshell
(
    cd "$RETRIEVER_DIR" || exit
    conda activate "$RETRIEVER_ENV"
    
    # Check if activation worked
    if [ $? -ne 0 ]; then echo "Failed to activate Retriever env"; exit 1; fi

    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export EMB_API_KEY="EMPTY"

    exec python -u -m src.deploy.run \
        --external_emb_api_url "http://localhost:$VLLM_PORT/v1/embeddings" \
        --external_emb_model_name "$MODEL_NAME" \
        --deploy_faiss_index_path "$FAISS_INDEX_TEMPLATE" \
        --deploy_metadata_path "AUTO" \
        --host "0.0.0.0" \
        --port "$RETRIEVER_PORT" \
        --max_concurrent_requests 64 \
        --faiss_device cpu
) > "$LOG_DIR/${MODEL_SAFE_NAME}_retriever.log" 2>&1 &

echo "Use 'tail -f $LOG_DIR/${MODEL_SAFE_NAME}_vllm.log' to monitor."
echo "Use 'pkill -f vllm' and 'pkill -f src.deploy.run' to stop."
