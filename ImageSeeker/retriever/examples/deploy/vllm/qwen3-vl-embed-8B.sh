indices="0"
num_indices=$(echo $indices | wc -w)

for ii in $indices; do
    echo clear > ~/.cfile${ii}
done

export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
python -m vllm.entrypoints.openai.api_server \
    --runner pooling \
    --trust-remote-code \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --model "Qwen/Qwen3-VL-Embedding-8B" \
    --port 51250 \
    --tensor-parallel-size $num_indices

for ii in $indices; do
    echo > ~/.cfile${ii}
done
