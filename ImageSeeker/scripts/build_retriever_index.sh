#!/bin/bash

# ==============================================================================
# Build Retriever Index Script
# ==============================================================================
# This script helps build FAISS indices for the DISBench dataset.
# The indices are required before deploying the retriever service.
#
# Usage:
#   bash scripts/build_retriever_index.sh [OPTIONS]
#
# Options:
#   -m, --model          Model name (default: Qwen/Qwen3-VL-Embedding-8B)
#   -p, --port           API port (default: 51250)
#   -d, --dataset        Dataset path (default: ../DISBench)
#   -u, --user-ids       Specific user IDs to process (optional, space-separated)
#   -c, --concurrent     Max concurrent requests (default: 64)
#   -h, --help           Show this help message
#
# Examples:
#   # Build index for all users with 8B model
#   bash scripts/build_retriever_index.sh
#
#   # Build index for specific users
#   bash scripts/build_retriever_index.sh -u "15352839@N00 7664723@N05"
#
#   # Build index for 2B model
#   bash scripts/build_retriever_index.sh -m Qwen/Qwen3-VL-Embedding-2B -p 51251
#
# ==============================================================================

# ---------------------------------------------------------
# 1. Helper Functions
# ---------------------------------------------------------
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -m, --model          Model name (default: Qwen/Qwen3-VL-Embedding-8B)"
    echo "  -p, --port           API port (default: 51250)"
    echo "  -d, --dataset        Dataset path (default: ../DISBench)"
    echo "  -u, --user-ids       Specific user IDs to process (optional, space-separated)"
    echo "  -c, --concurrent     Max concurrent requests (default: 64)"
    echo "  -h, --help           Show this help message"
    echo ""
    echo "Examples:"
    echo "  bash scripts/build_retriever_index.sh"
    echo "  bash scripts/build_retriever_index.sh -m Qwen/Qwen3-VL-Embedding-2B -p 51251"
    echo "  bash scripts/build_retriever_index.sh -u \"15352839@N00 7664723@N05\""
    exit 1
}

# ---------------------------------------------------------
# 2. Configuration & Setup
# ---------------------------------------------------------

# Detect the project root (assuming script is in root/scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RETRIEVER_DIR="$PROJECT_ROOT/retriever"

# Default Values
MODEL_NAME="Qwen/Qwen3-VL-Embedding-8B"
API_PORT="51250"
DATASET_PATH="../DISBench"
USER_IDS=""
MAX_CONCURRENT="64"

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -m|--model) MODEL_NAME="$2"; shift ;;
        -p|--port) API_PORT="$2"; shift ;;
        -d|--dataset) DATASET_PATH="$2"; shift ;;
        -u|--user-ids) USER_IDS="$2"; shift ;;
        -c|--concurrent) MAX_CONCURRENT="$2"; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Derived Configuration
MODEL_SAFE_NAME="${MODEL_NAME##*/}"  # Extract part after last /
MODEL_SAFE_NAME="${MODEL_SAFE_NAME,,}"  # Convert to lowercase
MODEL_SAFE_NAME="${MODEL_SAFE_NAME//-/_}"  # Replace hyphens with underscores

IMAGE_FOLDER="$DATASET_PATH/user_images"
OUTPUT_DIR="$RETRIEVER_DIR/results/retriever_faiss_corpus/${MODEL_SAFE_NAME}"
API_URL="http://localhost:${API_PORT}/v1/embeddings"

# ---------------------------------------------------------
# 3. Pre-flight Checks
# ---------------------------------------------------------

echo "===================================================================="
echo "Build Retriever Index"
echo "===================================================================="
echo "Model:           $MODEL_NAME"
echo "API URL:         $API_URL"
echo "Dataset Path:    $DATASET_PATH"
echo "Image Folder:    $IMAGE_FOLDER"
echo "Output Dir:      $OUTPUT_DIR"
echo "Max Concurrent:  $MAX_CONCURRENT"
if [ -n "$USER_IDS" ]; then
    echo "User IDs:        $USER_IDS"
else
    echo "User IDs:        All users"
fi
echo "===================================================================="
echo ""

# Check if image folder exists
if [ ! -d "$IMAGE_FOLDER" ]; then
    echo "❌ Error: Image folder not found at: $IMAGE_FOLDER"
    echo "   Please ensure the DISBench dataset is properly organized."
    echo "   Expected structure:"
    echo "     DISBench/"
    echo "     └── user_images/"
    echo "         └── {user_id}/"
    echo "             ├── {photo_id}.jpg"
    echo "             └── ..."
    exit 1
fi

# Check if API is accessible
echo "Checking if API is accessible at $API_URL..."
if ! curl -s --max-time 3 "$API_URL" > /dev/null 2>&1; then
    echo "⚠️  Warning: Cannot connect to API at $API_URL"
    echo "   Please ensure the vLLM embedding service is running:"
    echo ""
    echo "   conda activate vllm_env"
    echo "   CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \\"
    echo "       --model $MODEL_NAME \\"
    echo "       --port $API_PORT \\"
    echo "       --gpu-memory-utilization 0.9 \\"
    echo "       --runner pooling \\"
    echo "       --trust-remote-code"
    echo ""
    read -p "Continue anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# ---------------------------------------------------------
# 4. Build FAISS Index
# ---------------------------------------------------------

echo ""
echo "Starting index building process..."
echo "This may take a while depending on the dataset size."
echo ""

# Change to retriever directory
cd "$RETRIEVER_DIR" || exit 1

# Build user_ids argument if specified
USER_IDS_ARG=""
if [ -n "$USER_IDS" ]; then
    USER_IDS_ARG="--user_ids $USER_IDS"
fi

# Run the encoding script
python -m src.driver.server_encode \
    --image_folder "$IMAGE_FOLDER" \
    --output_dir "$OUTPUT_DIR" \
    --api_url "$API_URL" \
    --model_name "$MODEL_NAME" \
    --api_key "EMPTY" \
    --buffer_size 100 \
    --max_concurrent "$MAX_CONCURRENT" \
    --max_pixels 36000000 \
    --max_file_size_mb 10.0 \
    --max_retries 3 \
    --build_faiss_index \
    --faiss_index_type flat \
    $USER_IDS_ARG

# Check if the process was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "===================================================================="
    echo "✅ Index building completed successfully!"
    echo "===================================================================="
    echo "Output directory: $OUTPUT_DIR"
    echo ""
    echo "Next steps:"
    echo "1. Deploy the retriever service:"
    echo "   bash scripts/deploy_vllm_retriever.sh -m $MODEL_NAME"
    echo ""
    echo "2. Or evaluate the retriever:"
    echo "   python -m src.run_retriever --dataset-path $DATASET_PATH --retriever $MODEL_NAME"
    echo "===================================================================="
else
    echo ""
    echo "===================================================================="
    echo "❌ Index building failed!"
    echo "===================================================================="
    echo "Please check the error messages above and try again."
    exit 1
fi

