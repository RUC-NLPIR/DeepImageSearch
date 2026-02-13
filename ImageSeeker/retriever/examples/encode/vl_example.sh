indices="0 1 2 3"
num_indices=$(echo $indices | wc -w)
for ii in $indices; do echo clear > /home/oppoer/.cfile${ii}; done

export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 python -m src.driver.encode \
    --model_name_or_path "OpenSearch-AI/Ops-MM-embedding-v1-7B" \
    --pooling "last" \
    --dtype bfloat16 \
    --bf16 \
    --dataset_path "./configs/example_corpus.jsonl" \
    --append_eos_token \
    --num_proc 64 \
    --num_encoding_processes $num_indices \
    --encode_output_path ./output/corpus/vl_example_encode_corpus.pkl \

for ii in $indices; do echo >/home/oppoer/.cfile${ii}; done