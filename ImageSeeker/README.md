# ImageSeeker

## Usage

##### Prepare the dataset
Download the [DISBench](https://github.com/xxx/DeepImageSearch/DISBench/README.md).


##### Set up the environment

Create your ".env" file:

```
OPENAI_API_KEY=
OPENAI_BASE_URL=

ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=

GOOGLE_API_KEY=
GOOGLE_BASE_URL=

QWEN_API_KEY=
QWEN_BASE_URL=

ZAIORG_API_KEY=
ZAIORG_BASE_URL=

ZAI_API_KEY=
ZAI_BASE_URL=

SERPER_API_KEY=
SERPER_API_URL=

ANDES_AK="AISearch"
ANDES_SK=

SEARCH_API_URL_MAP='{"Qwen/Qwen3-VL-Embedding-2B": "http://0.0.0.0:51281/global_user_search", "Qwen/Qwen3-VL-Embedding-8B": "http://0.0.0.0:51282/global_user_search", "ByteDance/Seed-1.6-Embedding": "http://0.0.0.0:51283/global_user_search"}'

OPENCAGE_API_KEY=
```


Create a new environment:

```
conda create -n image_seeker python=3.11
conda activate image_seeker
cd ImageSeeker
pip install -r requirements.txt
```

Create your own vllm environment:
```
conda create -n vllm_env python=3.11
conda activate vllm_env
pip install vllm
```


##### Build the retriever index

Before deploying the retriever, you need to build FAISS indices from the DISBench dataset images. The indices will be stored in `retriever/results/retriever_faiss_corpus/`.

**Step 1: Organize your dataset**

Ensure your DISBench dataset has the following structure:

```
DISBench/
├── metadata/
│   └── {user_id}.jsonl
├── user_images/
│   └── {user_id}/
│       ├── {photo_id}.jpg
│       └── ...
└── queries.jsonl
```

**Step 2: Start the vLLM embedding service** (if using vLLM-based models like Qwen)

```bash
conda activate vllm_env
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-VL-Embedding-8B \
    --port 51250 \
    --gpu-memory-utilization 0.9 \
    --runner pooling \
    --trust-remote-code
```

Wait until you see "Application startup complete." in the terminal.

**Step 3: Build the FAISS index**

**Option A: Use the convenient build script (recommended)**

```bash
bash scripts/build_retriever_index.sh -m Qwen/Qwen3-VL-Embedding-8B -p 51250
```

For the 2B model:
```bash
bash scripts/build_retriever_index.sh -m Qwen/Qwen3-VL-Embedding-2B -p 51251
```

**Option B: Run the encoding script directly**

Run the encoding script to build FAISS indices for all users:

```bash
cd retriever
conda activate image_seeker

python -m src.driver.server_encode \
    --image_folder ../DISBench/user_images \
    --output_dir ./results/retriever_faiss_corpus/qwen3_vl_embedding_8b \
    --api_url http://localhost:51250/v1/embeddings \
    --model_name Qwen/Qwen3-VL-Embedding-8B \
    --api_key EMPTY \
    --max_concurrent 64 \
    --build_faiss_index \
    --faiss_index_type flat
```

This will create FAISS index files at `retriever/results/retriever_faiss_corpus/{model_name}/{user_id}/{user_id}.faiss` for each user.

For the 2B model, use a different output directory and port (change `qwen3_vl_embedding_8b` to `qwen3_vl_embedding_2b` and port `51250` to `51251`).

**Optional: Process specific users only**

To build indices for specific users, add the `--user_ids` parameter:

```bash
python -m src.driver.server_encode \
    ... \
    --user_ids "15352839@N00" "7664723@N05"
```


##### Deploy the retriever

Deploy the retriever, where "-m" is the model name, "-v" is the vllm environment, "-r" is the retriever environment, "-g" is the gpu id.

```
bash scripts/deploy_vllm_retriever.sh -m Qwen/Qwen3-VL-Embedding-2B -v vllm_env -r image_seeker -g 0
bash scripts/deploy_vllm_retriever.sh -m Qwen/Qwen3-VL-Embedding-8B -v vllm_env -r image_seeker -g 1
bash scripts/deploy_api_retriever.sh
```

vLLM models could take some time to start up, track the process in the corresponding vllm log under `output/retriever_log` until you see "Application startup complete.".


##### Evaluate the retriever

Evaluate the retriever on the dataset:

```
python -m src.run_retriever --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-2B
python -m src.run_retriever --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-8B
```


##### Try a demo

Try a demo:

```
python -m src.demo --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-8B --agent qwen/qwen3-vl-32b-instruct --user-id "15352839@N00" --query "Find all photos of anchor sculptures taken in the city where the centennial monument was photographed."
```


##### Evaluate the agent

Run the agent on the dataset:

```
python -m src.run --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-8B --max-concurrent 8 --agent qwen/qwen3-vl-32b-instruct
```

All available models:
* openai/gpt-4o
* openai/gpt-5.2
* google/gemini-3-flash-preview
* google/gemini-3-pro-preview
* anthropic/claude-sonnet-4-5-20250929
* anthropic/claude-opus-4-5-20251101
* qwen/qwen3-vl-32b-instruct
* qwen/qwen3-vl-235b-a22b-instruct
* qwen/qwen3-vl-235b-a22b-thinking
* zai/glm-4.6v

Each experiment configuration will be hashed to an unique `run_id` to track this run. All mapping from `run_id` to the corresponding configuration will be saved at `output/run_ids.json`, and the results will be saved under `output/{run_id}`.

The output directory structure is as follows:

```
output
└── run
    ├── {run_id}
    │   ├── traces
    │   │   └── {query_id}
    │   │       └── agent_trace.jsonl    # every message of the agent trace
    │   ├── eval_samples.jsonl           # evaluation results per query
    │   ├── eval_summary.json            # evaluation results over all queries
    │   ├── predictions.jsonl            # prediction results per query
    │   └── run.log                      # log file
    └── run_ids.json                     # mapping from `run_id` to experimental configurtaion
```


##### Ablation study

Run the ablation study:

```
python -m src.run --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-8B --max-concurrent 8 --agent qwen/qwen3-vl-32b-instruct --without compress_memory
```

all available without options:
* image_search
* filter_metadata
* get_metadata
* view_photos
* web_search
* explicit_memory
* compress_memory


##### Test-time scaling

Run the test-time scaling study:

```
python -m src.run_scaling --dataset-path ../DISBench/ --retriever Qwen/Qwen3-VL-Embedding-8B --max-concurrent 8 --agent qwen/qwen3-vl-32b-instruct
```
