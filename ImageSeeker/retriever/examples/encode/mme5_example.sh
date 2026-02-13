indices="0 1 2 3"
num_indices=$(echo $indices | wc -w)
for ii in $indices; do echo clear > /home/oppoer/.cfile${ii}; done

export CUDA_VISIBLE_DEVICES=$(echo $indices | tr ' ' ',')
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 python -m src.driver.encode \
    --model_name_or_path "intfloat/mmE5-mllama-11b-instruct" \
    --chat_template "{{- bos_token -}}{%- for message in messages -%}    {%- if message['content'] is string -%}        {{- message['content'] -}}    {%- elif message['content'] is iterable -%}        {%- for content in message['content'] -%}            {%- if content['type'] == 'text' -%}                {{- content['text'] -}}            {%- elif content['type'] == 'image' -%}                {{- '<|image|>' -}}            {%- endif -%}        {%- endfor -%}    {%- endif -%}{%- endfor -%}" \
    --pooling "last" \
    --dtype bfloat16 \
    --bf16 \
    --dataset_path "./configs/example_corpus.jsonl" \
    --num_proc 64 \
    --num_encoding_processes $num_indices \
    --encode_output_path ./output/corpus/example_encode_corpus.pkl \

for ii in $indices; do echo >/home/oppoer/.cfile${ii}; done