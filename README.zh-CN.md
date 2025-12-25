# Local-Code-Guardian

[English](README.md) | [简体中文](README.zh-CN.md) | [Français](README.fr-FR.md)

一个本地、离线优先的代码审计系统，支持增量索引（基于 MD5）与内存检索，面向消费级 GPU 优化。

## 目标硬件

- GPU: NVIDIA RTX 3060 Laptop (6GB VRAM)
- RAM: 32GB

## 当前实现状态

- FastAPI 后端
  - `POST /audit`: 对代码片段进行审计，可选结合仓库上下文（增量 RAG）
  - `GET /health`: 运行时指标（CPU/RAM/进程 + GPU/显存，NVML 可用时）
- 增量索引
  - 基于 MD5 的变更检测
  - 仅对新增/修改文件重新 embedding
  - manifest 持久化到 `data/manifests/manifest.json`
- 向量存储
  - ChromaDB `PersistentClient` 落盘持久化（`data/chroma/`）
  - 运行时使用从 Chroma 加载的内存缓存（`VectorCache`）以降低检索延迟
- 向量化（Embeddings）
  - `sentence-transformers/all-MiniLM-L6-v2`
  - 当 `torch.cuda.is_available()` 时优先使用 GPU
- UI
  - Streamlit 前端
  - 展示审计报告 + PCA(2D) Plotly 散点图
  - 展示 `/health` 的 CPU/RAM/GPU 实时占用与请求耗时（timings）

## 项目结构

```
Local-Code-Guardian/
  backend/
    app/
      main.py
      api/
        routes_audit.py
        routes_health.py
      rag/
        embedder.py
        chroma_store.py
        retriever.py
      indexing/
        incremental_indexer.py
        manifest.py
        file_hashing.py
      analysis/
        pca.py
  frontend/
    streamlit_app.py
  data/
    chroma/
    manifests/
      manifest.json
  requirements.txt
```

## 前置条件

- Conda 环境（示例名称：`local-code-guardian`）
- Python 3.10
- CUDA 12.1
- 已在该环境中安装 PyTorch 2.5.1（CUDA 版本）
- 已安装 Ollama（支持 Windows）

## 安装 Python 依赖

在 conda 环境中执行：

```powershell
python -m pip install -r requirements.txt
```

注意：`requirements.txt` 中刻意不固定 `torch`，以避免覆盖你已安装的 CUDA 版 PyTorch。

## 下载 LLM 模型（Ollama）

```powershell
ollama pull llama3:8b-instruct-q4_K_M
```

你也可以通过 `OLLAMA_MODEL` 覆盖模型名称。

## 运行

### 启动后端

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 启动前端

```powershell
streamlit run frontend/streamlit_app.py
```

在终端输出中打开 Streamlit 给出的 URL。

## 使用方式

- 在 Streamlit 侧边栏：
  - 设置 `Backend URL`（默认 `http://localhost:8000`）
  - 可选填 `Git repo path` 启用增量索引 + 检索
  - 粘贴代码并点击 `Audit`
- UI 将显示：
  - 审计报告
  - `timings`（index/retrieve/llm/total + HTTP RTT）
  - PCA 散点图（新增/更新向量会高亮）
  - CPU/RAM/GPU 实时占用（自动刷新）

## 后端接口

- `POST /audit`
  - 请求体：`{ "code": "...", "prompt": "...", "repo_path": "...", "top_k": 5 }`
  - 返回：`{ report, retrieved, points, timings }`
- `GET /health`
  - 返回：`{ status, cpu, ram, process, gpu }`

## 配置

可用环境变量：

- `OLLAMA_BASE_URL`（默认 `http://localhost:11434/api`）
- `OLLAMA_MODEL`（默认 `llama3:8b-instruct-q4_K_M`）
- `OLLAMA_TIMEOUT_S`（默认 `600`）
- `OLLAMA_NUM_GPU`（可选，设置后会透传给 Ollama options）
- `CHROMA_PERSIST_DIR`（默认 `data/chroma`）
- `CHROMA_COLLECTION`（默认 `code`）
- `MANIFEST_PATH`（默认 `data/manifests/manifest.json`）
- `EMBEDDING_MODEL_NAME`（默认 `sentence-transformers/all-MiniLM-L6-v2`）

## 已知限制（当前）

- Chroma 用于持久化存储；检索基于从 Chroma 加载到内存的缓存。
- 目前索引按“整文件”embedding（尚未做 chunking）。
- Ollama 的 GPU layer 控制随版本变化；`OLLAMA_NUM_GPU` 作为可选参数保留。
