# MultiModalRetrieval 使用示例

本目录包含了MultiModalRetrieval的各种使用示例。

## 编码示例 (encode/)

#### 视觉语言模型编码
```bash
# 使用视觉语言模型进行编码，支持多GPU并行
# 修改脚本中的indices变量来指定使用的GPU
./examples/encode/vl_example.sh
```

#### MME5模型编码
```bash
# 使用MME5模型进行编码，支持多GPU并行
# 修改脚本中的indices变量来指定使用的GPU
./examples/encode/mme5_example.sh
```

### 多进程并行编码

#### 多GPU并行编码
```bash
# 使用多GPU进行并行编码
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 指定使用的GPU
python -m src.driver.encode \
    --model_name_or_path your_model_path \
    --corpus_path your_corpus_path \
    --encode_output_path encoded_corpus.faiss \
    --per_device_eval_batch_size 32 \
    --fp16
```

**多进程编码特点：**
- 自动检测可用GPU数量
- 每个GPU独立处理数据的一部分
- 自动合并所有进程的编码结果
- 支持通过`CUDA_VISIBLE_DEVICES`环境变量指定GPU

**使用方法：**
1. 设置环境变量指定GPU：`export CUDA_VISIBLE_DEVICES=0,1,2,3`
2. 运行编码命令，系统会自动检测GPU数量并启动相应数量的进程
3. 每个进程会在不同的GPU上独立进行编码
4. 所有进程完成后自动合并结果

**参数说明：**
- `--num_encoding_processes`: 进程数量（默认自动检测GPU数量）
- `--encoding_temp_dir`: 临时目录（可选，默认自动创建）
- `--per_device_eval_batch_size`: 每个GPU的批次大小
- `--dataloader_num_workers`: 数据加载器工作进程数

## 部署示例 (deploy/)

### 自动部署
```bash
# 自动检测环境并部署
./examples/deploy/deploy_auto.sh
```

### GPU部署
```bash
# 在GPU上部署服务
./examples/deploy/deploy_gpu.sh
```

### CPU部署
```bash
# 在CPU上部署服务
./examples/deploy/deploy_cpu.sh
```

### 外部API部署

使用外部API（如 Doubao 或 AndesGPT）进行编码，无需本地GPU：

```bash
# 配置环境变量
# 方式1: Doubao API (Bearer Token)
export EMB_API_KEY="your-api-key-here"

# 方式2: AndesGPT API (AK/SK)
export ANDES_AK="your-ak-here"
export ANDES_SK="your-sk-here"

# 运行部署脚本
./examples/deploy/deploy_external_api.sh
```

**特点：**
- 无需本地GPU，降低部署成本
- 支持 Doubao 和 AndesGPT 两种API
- 自动检测API类型并使用相应的认证方式
- 支持CPU/GPU FAISS索引（推荐使用 `--faiss_device cpu`）

**配置说明：**
- `--external_emb_api_url`: 外部API地址
- `--external_emb_model_name`: 模型名称
- `--faiss_device`: FAISS索引设备（cpu/gpu/auto）
- `--deploy_faiss_index_path`: FAISS索引文件路径
- `--deploy_metadata_path`: 元数据文件路径

### API使用说明

#### 基本检索 (/search)
```python
import requests

# 基本检索请求
response = requests.post("http://localhost:8000/search", json={
    "query": [
        {"type": "text", "content": "一只可爱的猫"}
    ],
    "top_k": 5
})
results = response.json()
# 返回: {"results": [...], "query_embedding": null}

# 同时返回query embedding
response = requests.post("http://localhost:8000/search", json={
    "query": [
        {"type": "text", "content": "一只可爱的猫"}
    ],
    "top_k": 5,
    "return_embedding": true
})
results = response.json()
# 返回: {"results": [...], "query_embedding": [0.123, -0.456, ...]}
```

#### 跨相册检索 (/search_cross_album)
```python
# 跨相册检索，同时返回embedding
response = requests.post("http://localhost:8000/search_cross_album", json={
    "query": [
        {"type": "image_path", "content": "/path/to/image.jpg"}
    ],
    "source_album": "album_name",
    "top_k": 10,
    "return_embedding": true
})
results = response.json()
# 返回: {"results": [...], "query_embedding": [0.123, -0.456, ...]}
```

**参数说明：**
- `query`: 查询内容，支持文本和图片路径
- `top_k`: 返回结果数量
- `return_embedding`: 是否返回query的embedding向量（默认false）
- `source_album`: (仅跨相册检索) 源相册名称

## 性能优化建议

### 多进程编码优化
1. **GPU选择**: 使用`CUDA_VISIBLE_DEVICES`指定高性能GPU
2. **批次大小**: 根据GPU内存调整`per_device_eval_batch_size`
3. **数据加载**: 增加`dataloader_num_workers`以提升数据加载速度
4. **精度设置**: 使用`--fp16`或`--bf16`减少内存使用

### 内存管理
- 多进程编码时，每个进程独立加载模型
- 总内存使用量 = 单进程内存 × 进程数
- 如果内存不足，可以减少进程数或使用更小的模型

### 存储优化
- 使用SSD作为临时目录以提升I/O性能
- 确保有足够的磁盘空间存储临时文件
- 编码完成后会自动清理临时文件

## 故障排除

### 常见问题
1. **CUDA内存不足**: 减少`per_device_eval_batch_size`或进程数
2. **进程启动失败**: 检查GPU可用性和权限
3. **结果合并失败**: 检查临时文件完整性和磁盘空间

### 调试方法
```bash
# 启用详细日志
export PYTHONPATH=/path/to/your/project
python -m src.driver.multiprocess_encode --help
```
