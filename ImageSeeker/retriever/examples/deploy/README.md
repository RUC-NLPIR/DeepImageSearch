# 多模态检索部署手册

本手册基于 `python -m src.deploy.run` 的完整部署流程整理，说明外部推理 API 与本地 GPU 双路径的工作原理、关键配置以及脚本的使用方法。推荐在动手前通读一遍，确保参数、索引与鉴权均已准备到位。

## 目录概览

- `deploy_external_api.sh`：调用外部嵌入 API（Doubao、AndesGPT 等）完成编码，所有推理由云端完成。
- `deploy_gpu_example.sh`：在本地加载多模态模型开展检索服务，脚本中包含 CPU/自动设备/多 GPU/离线模式的示例配置。
- `request_andesgpt_example.sh`：基于 `/search` 与 `/search_subset` 的 `curl` 调用示例，覆盖文本、图片 URL、本地图片路径等查询形态。
- `vl_pipa.sh`：离线编码示例，用于生成 PIPA 示例数据集的 FAISS 索引，可参考其流程自建索引。
- `request_example.sh`：空白脚本，占位用于自定义接口调用样例。

## 核心服务流程

1. **参数解析 (`src.deploy.app_context.parse_args`)**：
   - 通过 `HfArgumentParser` 同时解析 `ModelArguments`、`DataArguments`、`TevatronTrainingArguments` 以及部署相关参数。
   - 若指定 `--external_emb_api_url`，会创建 `ExternalApiClient` 并跳过本地 GPU 初始化，强制 `device=cpu` 并启用 `ExternalApiQueryEncoder`。
   - 否则，根据 `--device`/`training_args.device`/CUDA 可用性选择 `cuda` 或 `cpu`，并准备加载本地模型。

2. **资源加载 (`app_context.load`)**：
   - **本地模型模式**：
     - 使用 `AutoProcessor` 构建多模态输入流水线，必要时设置聊天模板。
     - 根据模型名称选择 `MllamaDenseModel`、`MultiModalDenseModel` 或 `ImageTextToTextDenseModel`，并加载至目标设备。
     - 封装为 `LocalModelQueryEncoder`，后续批处理时会调用其同步编码逻辑。
   - **FAISS 索引与元数据**：
     - 始终从 `deploy_faiss_index_path` 读取索引，依据 `--faiss_device` 决定放置在 CPU、GPU 或自动模式。
     - 自动查找同目录 `*_embeddings.npz` 获取 `photo_id` ↔ 向量位置映射（`photo_id_list` / `photo_id_to_index`）。缺失时会退回旧的 `metadata_keys` 行为，但子集检索功能将不可用。
     - 加载 `deploy_metadata_path`（JSONL，支持 `doc_id`/`photo_id`/`id`），用于在返回结果中补充 `text`、`image_path`。
   - **查询编码器初始化**：根据模式实例化 `ExternalApiQueryEncoder` 或 `LocalModelQueryEncoder`。

3. **请求调度 (`src.deploy.batch_manager`)**：
   - `QueryRequest` 通过 FastAPI `/search` 入口进入 `QUERY_QUEUE`。
   - `batch_processor` 以 10ms 超时或 64 条为上限打包批次，并区分纯 embedding 输入与需要重新编码的查询。
   - 本地模式会调用 `LocalModelQueryEncoder._encode_sync`，利用 `qwen_omni_utils.process_mm_info` 处理混合模态输入；外部模式并发调用 `ExternalApiClient.encode`（通过 `asyncio.Semaphore(max_concurrent_requests)` 限流）。
   - 编码结果统一做 L2 归一化，再调用 FAISS 搜索。若请求包含 `subset_photo_ids`，使用 `faiss.IDSelectorArray` 对候选集合做过滤。
   - 返回结果结构：`[{id, score, text, image_path}]`，可选地附带 `query_embedding`。

4. **生命周期管理 (`src.deploy.run`)**：
   - FastAPI `lifespan` 负责在服务启动时解析参数并加载资源，在关闭时取消批处理协程并释放资源。
   - 额外暴露 `/corpus_stats` 接口，返回向量总数、元数据条目数及 `photo_id` 映射数量，可用于部署后的健康检查。

## 一、准备工作

1. **依赖与环境**：
   - 在仓库根目录安装依赖：`pip install -r requirements.txt`。
   - GPU 部署前确认 CUDA、驱动版本满足模型推理需求。

2. **索引与元数据**：
   - 需要成对的 `*.faiss` 索引与 `*_embeddings.npz`（提供 photo_id 映射），以及以 JSONL 存储的元数据文件。
   - 若缺失 `*_embeddings.npz`，子集检索无法工作并会抛出异常（`_build_id_selector` 中会检测）。

3. **网络与权限**：
   - 外部 API 模式需确保能够访问目标 API 网关，且终端中已导出认证信息。
   - 本地模式需具备访问模型权重、索引文件与元数据文件的权限。

## 二、外部 Embedding API 部署

脚本：`deploy_external_api.sh`

1. **关键参数来源**：
   - `--external_emb_api_url` 与 `--external_emb_model_name` 会写入 `DataArguments`，决定 `ExternalApiClient` 的目标地址与模型。
   - `FAISS_INDEX_PATH`、`METADATA_PATH` 会映射到 `deploy_faiss_index_path` 与 `deploy_metadata_path`。

2. **鉴权逻辑**：
   - `ApiAuthConfig.from_env` 根据 URL 判断 API 类型。
   - AndesGPT 需 `ANDES_AK`/`ANDES_SK`（签名见 `APIAuthenticator._sign_andesgpt`）。
   - 其他 API 使用 `EMB_API_KEY` 生成 Bearer Token。

3. **编码调用**：
   - `ExternalApiClient._prepare_multimodal_inputs` 支持 `text`、`image_path`、`image_url` 三种输入。
   - 本地图片会在 `_resize_image_if_needed` 中完成压缩与格式转换（默认最大 3600 万像素、10MB）。
   - 请求体统一为 `{ "input": [...], "model": <model_name> }`，并在 `_parse_response` 中解析 `embedding` 字段。
   - 最终结果通过 `_ensure_normalized` 做单位化，以保证与 FAISS 余弦搜索兼容。

4. **并发控制**：
   - `--max_concurrent_requests` 会传递到 `ExternalApiQueryEncoder` 的信号量，限制同批次内与 API 的并发连接。
   - 批处理的最大规模与 10ms 聚合窗口由 `MAX_BATCH_SIZE` 与 `BATCH_TIMEOUT` 固定在代码中，必要时可在 `src.deploy.batch_manager` 调整。

5. **启动示例**：
   ```bash
   bash deploy_external_api.sh
   ```
   默认监听 `0.0.0.0:51280`，并强制 `--faiss_device cpu`，实现「0 GPU」部署。

6. **子集检索说明**：
   - `/search` 请求体加入 `"subset_photo_ids": ["123", "456"]` 即会触发 `_build_id_selector`。
   - 若枚举的 photo_id 未命中索引，FAISS 会返回 `-1` 结果；对于完全不命中的子集会直接返回空列表。

## 三、本地 GPU 服务部署

脚本：`deploy_gpu_example.sh`

1. **模型加载**：
   - 指定 `MODEL_PATH` 与显存相关配置后，`app_context.load` 会按模型名称选择对应的 `DenseModel` 类，并设置 `bf16/fp16`。
   - `LocalModelQueryEncoder` 使用 `processor.apply_chat_template` 构造多模态对话输入，再通过模型的 `encoder_model(query=inputs)` 拿到 `q_reps`。

2. **设备控制**：
   - 脚本默认设置 `CUDA_VISIBLE_DEVICES`，并在任务前后写入 `/home/oppoer/.cfile*` 作为 GPU 占用标记（可按需删除）。
   - 可通过 `--device cpu` 运行纯 CPU 模式，或取消注释多 GPU 示例实现在单进程内绑多卡。

3. **FAISS 设备**：
   - 默认 `--faiss_device auto`，代码会先尝试 `faiss.index_cpu_to_gpu`，失败后自动回落到 CPU。
   - 若确认环境中 GPU 资源紧张，可显式传入 `--faiss_device cpu`。

4. **启动示例**：
   ```bash
   bash deploy_gpu_example.sh
   ```
   默认监听 `0.0.0.0:8000`，单 worker。可通过增加 `--workers` 提升 CPU 模式吞吐量。

5. **离线模式**：
   - 取消脚本中的离线配置注释后，会在 `HF_HUB_OFFLINE=1` 环境下加载模型，确保权重、分词器已预先缓存。

## 四、接口契约

1. **请求结构 (`QueryRequest`)**：
   - `query`：数组，元素类型为 `text`/`image_url`/`image_path`/`embedding`。
   - `top_k`：返回结果数量，默认 5。
   - `return_embedding`：是否在响应中附带查询向量。
   - `subset_photo_ids`：可选，限制检索范围。
   - 注意：若 `query` 中包含 `embedding`，必须单独作为唯一条目，不可与其他模态混用。

2. **响应结构 (`QueryResponse`)**：
   ```json
   {
     "results": [
       {
         "id": "photo_123",
         "score": 0.81,
         "text": "...",
         "image_path": "..."
       }
     ],
     "query_embedding": [...]
   }
   ```

3. **文件校验**：`/search` 在接收到 `image_path` 时会通过 `Path.is_file()` 检查路径是否存在，不存在则直接返回 404。

4. **监控接口**：`GET /corpus_stats` 会返回 FAISS 向量总数、元数据条目数以及 photo_id 映射数，可作为部署后的快速健康检查。

## 五、索引与数据更新

- 使用 `vl_pipa.sh` 可参考 `src.driver.encode` 的离线编码流程：设置 `HF_HUB_OFFLINE`、指定 `dataset_path` 与 `encode_output_path`，批量生成新的 `.faiss` 与 `_embeddings.npz`。
- 更新索引后务必同步更新部署脚本中的路径，并确认元数据文件与索引的 photo_id 一致。

## 六、验证与排障

1. **快速验证**：
   ```bash
   bash request_andesgpt_example.sh
   ```
   修改 `HOST`/`PORT` 后即可验证文本检索、图文混合、子集检索等场景。

2. **常见问题排查**：
   - 认证失败 → 检查环境变量或 API 权限是否生效。
   - 返回为空 → 确认 FAISS 与元数据路径是否正确、`top_k` 是否大于 0、子集列表是否命中索引。
   - 子集检索报错 → 确认 `*_embeddings.npz` 是否存在且与 `.faiss` 维持一致数量。
   - GPU/显存异常 → 外部 API 模式建议使用 `--faiss_device cpu`；本地模式可在脚本中调整 `indices`、降低 `bf16` 到 `fp16`/`fp32`。

3. **日志与监控**：
   - `batch_processor` 会打印批次大小；若需要更详细的日志，可在 `ExternalApiClient` 中开启 `logging`。
   - 建议结合 Uvicorn/系统日志或增加 APM 监控外部 API 的延迟与错误。

## 七、上线建议

- 将服务进程纳入 `systemd`/`supervisord` 管理，确保异常退出后自动拉起。
- 对外提供服务时增加网关（Nginx / APISIX），并对 `/search` 做访问频率限制。
- 将敏感配置（API Key、AK/SK、模型路径）放入环境变量或专用配置中心，避免提交到仓库。
- 定期调用 `/corpus_stats` 或运行自定义的健康检查脚本，确保索引与元数据未被意外替换。

如需调整更底层的编码或批处理逻辑，可参考 `src.deploy.query_encoder`、`src.common.external_api_client`、`src.deploy.batch_manager` 等源码获取更详细的实现细节。

