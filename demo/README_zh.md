# DeepImageSearch Web Demo

基于 **FastAPI + React** 的可视化 Web 演示，让你在浏览器中浏览照片图库、用自然语言搜索照片，并**实时观看 AI Agent 的推理过程**。

## 与 ImageSeeker CLI 的区别

你可能已经熟悉了 `ImageSeeker/src/demo.py` 的用法：

```bash
# ImageSeeker CLI 方式（命令行参数，需要完整环境）
python -m src.demo \
  --dataset-path ../DISBench/ \
  --retriever Qwen/Qwen3-VL-Embedding-8B \
  --agent openai/gpt-4o \
  --user-id "15352839@N00" \
  --query "Find all photos of sunsets"
```

Web Demo 和 CLI 的核心区别如下：

| | ImageSeeker CLI (`src/demo.py`) | Web Demo (`demo/server.py`) |
|---|---|---|
| **运行方式** | `python -m src.demo --参数...` | `uvicorn demo.server:app` |
| **参数传递** | 命令行参数 (`--agent`, `--retriever`) | 环境变量 (`DEMO_AGENT`, `DEMO_RETRIEVER`) |
| **数据来源** | 必须使用 DISBench 数据集 (`--dataset-path`) | 只需一个图片文件夹 (`DEMO_IMAGE_DIR`) |
| **用户选择** | 必须指定 `--user-id` | 自动加载整个图片目录 |
| **查询方式** | 命令行 `--query "..."` 一次性运行 | 浏览器中随时输入，可反复搜索 |
| **输出形式** | 终端文本打印 | 浏览器可视化（动画、照片灯箱、推理步骤） |
| **Mock 模式** | 无，必须有 Retriever + LLM | 有，一条命令即可体验完整 UI |
| **前置依赖** | vLLM 服务 + FAISS 索引 + LLM API Key | Mock 模式：无任何依赖 |

**最关键的区别**：CLI 必须先完成 ImageSeeker README 中的全部准备工作（构建 FAISS 索引、部署 vLLM Retriever、配置 API Key），而 Web Demo 的 **Mock 模式只需要一个图片文件夹就能跑起来**。

## 快速开始（3 步跑起来）

### 第 1 步：安装依赖

```bash
# 后端依赖
cd demo
pip install -r requirements.txt

# 前端构建（只需执行一次）
cd frontend
npm install && npm run build
cd ../..
```

### 第 2 步：配置 `.env` 文件

在 `demo/` 目录下创建 `.env` 文件（已预配好，可直接使用）：

```bash
# === Web Demo 配置 ===
DEMO_IMAGE_DIR=DISBench/images/15352839@N00   # 图片目录（必填）
DEMO_MOCK=1                                    # Mock 模式（无需其他服务）

# === 以下仅 Live 模式需要（Mock 模式可忽略）===
# DEMO_METADATA_PATH=DISBench/metadata/15352839@N00.jsonl
# DEMO_RETRIEVER=Qwen/Qwen3-VL-Embedding-8B
# DEMO_AGENT=openai/gpt-4o

# === ImageSeeker 通用配置（Live 模式需要）===
# OPENAI_API_KEY=sk-...
# SEARCH_API_URL_MAP={"Qwen/Qwen3-VL-Embedding-8B": "http://localhost:51282/global_user_search"}
```

> `.env` 文件位于 `demo/.env`，无论从哪个目录运行 `uvicorn` 都能正确加载。

你也可以用任意图片文件夹代替 DISBench：

```bash
DEMO_IMAGE_DIR=my_photos    # 支持 jpg/jpeg/png/webp/bmp/gif
```

### 第 3 步：启动

```bash
# 从项目根目录运行（会自动读取 .env 文件）
uvicorn demo.server:app --port 8000
```

打开浏览器访问 **http://localhost:8000** ，你会看到：
1. 照片图库（按日期分组展示）
2. 顶部搜索栏，点击进入 AI 搜索
3. 点击搜索建议或输入任意文字，观看 Agent 推理过程的动画演示

> **注意**：Mock 模式下搜索结果是随机的，不会真正理解你的查询内容。它的目的是展示 UI 交互效果。

## 如果你想用真实的 AI 搜索（Live 模式）

Live 模式会调用真正的 ImageSeeker Agent，因此**前置条件和 CLI 完全一致**：

### 前置条件（同 ImageSeeker）

1. **已构建 FAISS 索引** — 按照 `ImageSeeker/README.md` 的 "Build the retriever index" 步骤完成
2. **已部署 Retriever 服务** — `bash scripts/deploy_vllm_retriever.sh ...` 已运行且日志显示 "Application startup complete."
3. **已配置 `.env` 文件** — 包含 `OPENAI_API_KEY`（或其他 LLM 的 Key）和 `SEARCH_API_URL_MAP`
4. **已安装 ImageSeeker 依赖** — `cd ImageSeeker && pip install -r requirements.txt`

### 启动 Live 模式

在 `demo/.env` 文件中修改配置（去掉 `DEMO_MOCK`，加上 Retriever 和元数据路径）：

```bash
# demo/.env
DEMO_IMAGE_DIR=DISBench/images/15352839@N00
DEMO_METADATA_PATH=DISBench/metadata/15352839@N00.jsonl
DEMO_RETRIEVER=Qwen/Qwen3-VL-Embedding-8B
DEMO_AGENT=openai/gpt-4o

# ImageSeeker 通用配置
OPENAI_API_KEY=sk-...
SEARCH_API_URL_MAP={"Qwen/Qwen3-VL-Embedding-8B": "http://localhost:51282/global_user_search"}
```

然后启动（会自动读取 `.env`）：

```bash
uvicorn demo.server:app --port 8000
```

### 使用自己的照片（非 DISBench）

如果你想用自己的照片而不是 DISBench 数据集：

1. 把照片放到一个文件夹，如 `my_photos/`
2. 创建元数据文件 `my_photos_metadata.jsonl`，每行格式如下：

```jsonl
{"photo_id": "IMG_001", "taken_time": "2024-06-15 14:30:00", "address": "United States, California, San Francisco"}
{"photo_id": "IMG_002", "taken_time": "2024-07-20 09:15:00", "address": "Japan, Tokyo, Shibuya"}
```

其中 `photo_id` 对应文件名（不含扩展名），`taken_time` 和 `address` 用于 Agent 的元数据查询工具。

3. **为你的照片构建 FAISS 索引并部署 Retriever**（这步最复杂，参考 ImageSeeker README）
4. 在 `.env` 中配置好后启动 `uvicorn demo.server:app --port 8000`

## 全部环境变量参考

| 变量名 | 必需 | 默认值 | 说明 |
|--------|------|--------|------|
| `DEMO_IMAGE_DIR` | 是 | - | 图片目录路径（如 `DISBench/images/15352839@N00`） |
| `DEMO_MOCK` | 否 | `false` | 设为 `1` 启用 Mock 模式（无需外部服务） |
| `DEMO_METADATA_PATH` | Live 模式需要 | - | 元数据 JSONL 文件路径 |
| `DEMO_RETRIEVER` | Live 模式需要 | - | Retriever 模型名（如 `Qwen/Qwen3-VL-Embedding-8B`） |
| `DEMO_AGENT` | 否 | `openai/gpt-4o` | Agent LLM 模型 |
| `DEMO_MEMORYMANAGER` | 否 | `openai/gpt-4o-mini` | Memory 压缩模型 |
| `DEMO_MAX_TURNS` | 否 | `30` | Agent 最大迭代轮数 |
| `DEMO_MAX_CONTEXT_TOKENS` | 否 | `65536` | 上下文 token 预算 |
| `DEMO_WITHOUT` | 否 | `""` | 逗号分隔的排除工具列表 |
| `DEMO_USER_ID` | 否 | `image_dir` 的目录名 | 覆盖从 `DEMO_IMAGE_DIR` basename 推断的 user_id |

对比 CLI 的参数映射关系：

| CLI 参数 | 对应环境变量 | 说明 |
|----------|------------|------|
| `--dataset-path` | 无直接对应 | Web Demo 拆分为 `DEMO_IMAGE_DIR` + `DEMO_METADATA_PATH` |
| `--user-id` | 无 | Web Demo 直接加载整个目录，不需要 user-id |
| `--retriever` | `DEMO_RETRIEVER` | 相同含义 |
| `--agent` | `DEMO_AGENT` | 相同含义 |
| `--query` | 无 | Web Demo 在浏览器中输入 |
| `--max-turns` | `DEMO_MAX_TURNS` | 相同含义 |
| `--mock` | `DEMO_MOCK` | Web Demo 独有，CLI 无对应选项 |

## 前端开发模式

如果你需要修改前端代码并实时预览：

```bash
# 终端 1：启动后端（提供 API）
DEMO_IMAGE_DIR=my_photos DEMO_MOCK=1 uvicorn demo.server:app --port 8000

# 终端 2：启动前端开发服务器（Vite，支持热更新）
cd demo/frontend
npm run dev
# 访问 http://localhost:5173（会自动代理 /api 请求到 8000 端口）
```

---

## 目录结构

```
demo/
├── server.py                 # FastAPI 后端（SSE 搜索流、图片服务、图库分页 API）
├── mock.py                   # Mock Agent（模拟 3-turn 推理流程，不需要任何外部服务）
├── requirements.txt          # Python 依赖：fastapi, uvicorn, sse-starlette, langchain-core, langchain-openai, langgraph
├── __init__.py
└── frontend/                 # React 前端
    ├── index.html
    ├── package.json          # React 19, Zustand 5, Framer Motion 11, Tailwind CSS 4
    ├── vite.config.ts        # 开发模式代理 /api → localhost:8000
    └── src/
        ├── main.tsx          # 入口
        ├── App.tsx           # 根组件
        ├── index.css         # 设计令牌 + 深浅色主题 + 动画
        ├── api/
        │   ├── types.ts      # SSEEvent, Step, DateGroup 等类型
        │   └── sse.ts        # SSE 客户端
        ├── stores/
        │   ├── galleryStore.ts   # 图库状态（分组、分页、搜索开关）
        │   └── searchStore.ts    # 搜索状态（步骤、结果、主题）
        ├── lib/
        │   ├── animations.ts     # Framer Motion 动画变体
        │   └── cn.ts
        └── components/
            ├── NavBar.tsx            # 导航栏（品牌 + AI 搜索入口）
            ├── ThemeToggle.tsx       # 深浅色主题切换按钮
            ├── SearchOverlay.tsx     # 全屏搜索覆盖层
            ├── SuggestionPills.tsx   # 搜索建议（8 个预设查询）
            ├── SearchView.tsx        # 搜索结果（左侧步骤 + 右侧照片）
            ├── StepTimeline.tsx      # Agent 步骤时间线
            ├── StepItem.tsx          # 单步骤（紫色推理/青色工具/绿色照片）
            ├── ResultsHero.tsx       # 搜索结果展示
            ├── GalleryView.tsx       # 照片图库（无限滚动）
            ├── DateSection.tsx       # 日期分组（自适应网格）
            ├── DateHeader.tsx        # 日期标题栏（日期 + 地点）
            ├── GalleryTile.tsx       # 图库单张照片缩略图
            ├── GridDensityControl.tsx # 网格密度调节控件
            ├── PhotoCanvas.tsx       # 照片画布渲染
            ├── PhotoCard.tsx         # 搜索结果照片卡片（含匹配分数）
            ├── PhotoGrid.tsx         # 照片网格布局
            └── Lightbox.tsx          # 全屏照片灯箱
```

## 设计思路

### UI 设计

- **科技感主题**：indigo/purple/cyan 渐变色系，玻璃态导航栏，深色模式为默认
- **AI 搜索突出**：导航栏中央大尺寸搜索入口，"AI" 渐变徽章
- **推理过程可视化**：Agent 每步以三色分区展示（紫色=推理思考，青色=工具调用，绿色=发现照片），照片带匹配分数，可点击放大
- **响应式**：手机/平板/桌面/超宽屏自适应
- **深浅色切换**：通过 CSS 自定义属性全局切换

### 后端架构

- **SSE 流式通信**：Agent 的每一步推理（reasoning → tool_call → tool_result → photos → result）实时推送到前端
- **图库分页**：`/api/library` 按日期倒序分组，游标分页，前端 IntersectionObserver 自动加载
- **图片服务**：`/api/photos/{id}` 直接返回本地图片文件，带缓存头
- **Live 模式**：直接调用 `ImageSeeker/src/agent/graph.py` 的 `build_graph()` + `graph.astream()`，与 CLI 共享完全相同的 Agent 核心
