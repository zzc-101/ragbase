# ragbase

轻量、可自托管的多知识库 RAG 服务，聚焦检索与问答本身（不带用户体系）。对 PDF / Word / Markdown / 文本资料做**混合检索 + 精排 + 低分拒答 + 引用溯源**，提供 **Web 界面**、**HTTP API**、**命令行**和 **MCP 服务**四种使用方式。

检索得分不够时直接拒答、不调用大模型；有依据时先摘录片段再作答，每条结论都能追溯到文件、页码、章节以及前后文。

## 特性

- **多知识库管理**：按主题创建多个相互隔离的知识库（独立文档目录、向量索引、BM25 快照与评测数据）；每个库可单独配置切片参数（`chunk_size` / `chunk_overlap`），支持切片预览和在线重建索引。
- **混合检索与前后文**：向量召回 + BM25（jieba 中文分词）两路 RRF 融合，再用 Reranker 精排；支持按文档范围过滤，以及按 `chunk_id` 拉取前后相邻片段，补全被切分截断的表格、公式或长段落。
- **低分拒答与引用溯源**：最相关片段得分低于阈值时直接拒答；回答附带 `[n]` 引用，对应文件名、页码、PDF 书签章节和各路检索得分。
- **多轮对话与推理展示**：内置对话 Agent，按需触发检索并支持 SSE 流式输出；大模型返回思考过程（如推理模型的 `reasoning_content`）时，界面以折叠块流式展示；会话与引用持久化在内置 SQLite 中，不依赖外部数据库。
- **命中测试与检索体检**：
  - **命中测试页**：直接输入问题，实时调节检索模式（混合 / 向量 / 关键词）、`Top K`、拒答阈值和文档范围，对比精排前后候选、查看前后文，并可一键存为评测题。
  - **检索体检页 & `ragbase diagnose`**：不调用大模型，测出当前参数下各阶段的召回质量与耗时，给出调参建议；体检报告存入数据库，支持历史对比与题集导入导出。
- **MCP 服务接入**：内置 Streamable HTTP（`POST /mcp`）和 stdio 桥接（`ragbase mcp`），可直接接入 Claude Desktop、Cursor、Windsurf 等客户端，复用已启动服务里的模型与索引，不重复占显存。
- **模型与向量库可替换**：embedding / reranker 支持本地 Qwen3（Apple Silicon / CUDA / CPU）或云端 API；大模型兼容任意 OpenAI 协议服务；向量库支持 Chroma（默认）与 Qdrant，可无损迁移。
- **安全与运维**：可选静态 API Key 鉴权（默认拒绝 + 公开白名单）、CORS、`ragbase doctor` 环境自检。

## Web 界面

启动服务后打开 <http://127.0.0.1:8000/>，主要分为两块：

- **对话页**（`/kb/:kbId`）：极简左侧栏包含「新对话」「知识库管理」与跨库历史对话；顶部随时切换当前知识库，支持按文档限定检索范围、思考过程折叠流式展示、引用溯源抽屉及前后文展开。
- **知识库管理**（`/kbs`）：查看全部知识库状态或新建知识库；进入单个库后通过顶部标签切换 **文档管理**（上传 / 删除 / 增量入库）、**命中测试**（交互调参与召回排查）、**检索体检**（题集管理与报告对比）、**库设置**（简介、切片参数预览与重建）。

## 架构

```mermaid
flowchart LR
    A["文档<br>PDF · docx · md · txt"] --> B["解析 · 清洗 · 按库切分"] --> C["embedding"] --> D[("向量库<br>Chroma / Qdrant")]
    Q["问题 / MCP 工具调用"] --> E["向量召回 + BM25 召回"]
    D --> E
    E --> F["RRF 融合 Top20"] --> G["Reranker 精排 Top5"] --> H{"得分 ≥ 阈值？"}
    H -- 否 --> I["拒答（不调用大模型）"]
    H -- 是 --> J["/search 命中返回 · /mcp 片段与前后文<br>/ask 固定问答 · /chat Agent 流式对话"] --> K["结果 + 引用 + 前后文"]
```

细节见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

你需要：**一个 OpenAI 兼容的大模型服务**（OpenAI、DeepSeek、通义、火山方舟、本地 Ollama / vLLM 等；配置 `RAG_LLM_BASE_URL` / `RAG_LLM_API_KEY` / `RAG_LLM_MODEL`，不配也能启动并做检索和命中测试）、**你的资料**，以及使用本地模型时约 2.2 GB 磁盘（首次下载一次；全云端模式无需下载）。三条路径任选其一，完成后访问 <http://127.0.0.1:8000/>。

### 路径 A：Docker Compose（CPU 版，不用装 Python / Node）

```bash
cp .env.example .env              # 编辑 .env：填 RAG_LLM_*；对外开放服务必须设置 RAG_API_KEY
mkdir -p ragbase-home/data        # 项目主目录（挂载为容器内 /data）；把文档放进 ragbase-home/data/
docker compose run --rm ragbase models download   # 首次：下载模型到 ragbase-models 卷（约 2.2 GB）
docker compose run --rm ragbase ingest            # 建立索引
docker compose up -d --build                      # 启动完整版
# 仅部署给其他项目提供检索能力的轻量化组件版（无前端、无 torch/Agent/评测）：
# cp docs/nexusflow.env.example .env.internal && docker compose -f docker-compose.internal.yml up -d --build
```

国内网络下载模型慢：`HF_ENDPOINT=https://hf-mirror.com docker compose run --rm ragbase models download`。卷、端口、Qdrant、新增文档等见 [docs/deployment.md](docs/deployment.md)。

### 路径 B：`scripts/start.sh`（克隆后一键，macOS / Linux）

```bash
git clone <本仓库地址> ragbase && cd ragbase
scripts/start.sh                  # 国内网络：HF_ENDPOINT=https://hf-mirror.com scripts/start.sh
```

脚本依次执行：检查 `uv` → 安装依赖 → 构建 Web 界面（有 `pnpm` 时）→ 生成 `.env` → 下载模型 → `ragbase doctor` → 启动服务。首次启动后编辑 `.env`，之后可以直接在 Web 界面的「知识库管理」里新建知识库并上传文档。

### 路径 C：手动

```bash
uv sync --extra full              # 完整版依赖（需要 Python >= 3.12 和 uv）；仅组件版用 uv sync --no-dev
uv run ragbase init               # 生成 data/、.env、bm25_userdict.txt（不覆盖已有文件）
$EDITOR .env                      # 填 RAG_LLM_BASE_URL / RAG_LLM_API_KEY / RAG_LLM_MODEL
uv run ragbase models download    # 下载 embedding + reranker（已缓存则跳过）
cp ~/你的资料/*.pdf data/          # 放文档（首次启动会自动归入默认知识库 kbs/default/data/）
uv run ragbase ingest             # 建立索引（首次会向量化全部文档）
uv run ragbase serve              # http://127.0.0.1:8000/
```

Web 界面需要前端构建产物：`scripts/build_web.sh`（Node 22 + pnpm）；未构建时 HTTP API 和 MCP 仍可正常使用。**排查配置问题请运行 `uv run ragbase doctor`**。

## 最小配置

`ragbase init` 生成的 `.env` 中示例默认注释。**本地模型**（默认）只需配置大模型三项：

```dotenv
RAG_LLM_BASE_URL=https://api.openai.com/v1
RAG_LLM_API_KEY=请替换为你的密钥
RAG_LLM_MODEL=gpt-4o-mini
# RAG_API_KEY=                  # 对外开放服务时必填：ragbase init --api-key 或 openssl rand -hex 32
```

**全云端**（无 GPU 机器：不下载模型、启动时不加载 torch；以下地址与模型名为示例）：

```dotenv
RAG_LLM_BASE_URL=...            # 同上
RAG_LLM_API_KEY=...
RAG_LLM_MODEL=...
RAG_EMBEDDING_PROVIDER=openai
RAG_EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
RAG_EMBEDDING_API_KEY=请替换为你的密钥
RAG_EMBEDDING_MODEL=BAAI/bge-m3
RAG_RERANKER_PROVIDER=api
RAG_RERANKER_BASE_URL=https://api.siliconflow.cn/v1
RAG_RERANKER_API_KEY=请替换为你的密钥
RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

更换 embedding 后需通过 Web 库设置重建或 `ragbase ingest --full` 重建索引；更换 reranker 后建议重新标定拒答阈值，详见 [docs/models.md](docs/models.md)。全部配置项见 [docs/configuration.md](docs/configuration.md)，模板见 [.env.example](.env.example)。

## 使用

### 命令行

```bash
uv run ragbase kb list                   # 查看全部知识库；kb create / kb delete 创建或删除
uv run ragbase ingest                    # 增量入库；ingest --full 全量重建
uv run ragbase ask                       # 命令行单次问答（--mode / --min-score / --source …）
uv run ragbase chat                      # 命令行多轮对话（/new 新会话，exit 退出）
uv run ragbase diagnose                  # 检索体检（不调用大模型），报告存入数据库
uv run ragbase eval --retrieval-only     # 检索评测（不调用大模型）
uv run ragbase questions import FILE     # 评测题集导入（--replace 替换全部）；questions export 导出
uv run ragbase mcp                       # MCP stdio 桥接，转发到运行中的 ragbase serve /mcp
uv run ragbase --help                    # 全部子命令：init models doctor serve mcp kb ingest ask chat eval diagnose questions migrate-store
```

### HTTP API 与 MCP

```bash
curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "关键路径法怎么计算总浮动时间"}'          # 启用鉴权时加 -H "Authorization: Bearer $RAG_API_KEY"
```

- 交互式 API 文档：<http://127.0.0.1:8000/docs>（多知识库接口通过 `?kb=<id>` 指定目标库，默认 `default`）。
- MCP 客户端接入（Streamable HTTP `POST /mcp` 与 stdio 桥接 `ragbase mcp`）见 [docs/mcp.md](docs/mcp.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/configuration.md](docs/configuration.md) | 全部配置项（由 `Settings` 生成）、优先级、`RAG_HOME` |
| [docs/models.md](docs/models.md) | 本地 / 云端模型、示例组合、HF 镜像、索引签名规则、阈值重新标定、硬件 |
| [docs/api.md](docs/api.md) | HTTP 接口（检索、问答、会话、文档、题集、体检、前后文）、鉴权、错误格式、SSE 事件 |
| [docs/mcp.md](docs/mcp.md) | MCP 服务端接入（Streamable HTTP / stdio 桥接）与邻接片段工具说明 |
| [docs/deployment.md](docs/deployment.md) | Docker Compose、start.sh、反向代理 / HTTPS、安全清单、备份（含 `ragbase.db`）、升级 |
| [docs/architecture.md](docs/architecture.md) | 解析 / 切分 / 增量入库 / 混合检索 / 拒答 / Agent / 数据库 / 向量库 / 模块地图 |
| [docs/evaluation.md](docs/evaluation.md) | 评测指标、运行方式、题集格式、校准工作流 |
| [docs/diagnostics.md](docs/diagnostics.md) | 体检（命令行与 Web）：题集、报告各项含义、历史与对比、建议规则与阈值 |
| [docs/development.md](docs/development.md) | 开发环境、前端、测试、CI、约定、如何扩展 |
| [docs/troubleshooting.md](docs/troubleshooting.md) | 常见问题与排错 |
| [CHANGELOG.md](CHANGELOG.md) | 更新日志 |

## 重要提示

- **对外开放必须设置 `RAG_API_KEY`**（监听 `0.0.0.0` / Docker 发布到非本机 / 公网），并放在 HTTPS 反向代理后面（密钥为明文 Bearer 令牌）。见[安全清单](docs/deployment.md#安全清单)。
- **服务运行期间不要直接运行 `ragbase ingest` / `ragbase ingest --full`**（避免与服务进程并发写索引）。服务在线时请使用 Web 界面「知识库管理」或 `POST /documents` / `POST /ingest` / 重建接口。
- **嵌入式 Qdrant**（仅设 `RAG_VECTOR_STORE=qdrant`）同一目录同一时刻只允许一个进程写入。
- 服务**必须单进程**运行，不要加 `--workers`。
- 命令在**项目主目录**（`RAG_HOME`，默认当前目录）下读写 `kbs/`、`ragbase.db` 和 `.env`；在其他目录运行前请设置 `RAG_HOME`。
- 知识库元数据、会话历史、评测题集与体检报告都保存在 `ragbase.db` 中，请定期做好备份（运行中不要直接拷贝单文件，见[备份](docs/deployment.md#备份)）。
- 不内置 OCR：扫描版 PDF（无文本层）需先自行 OCR 后再入库。

## 项目状态

- **尚未正式发布**（版本 `0.1.0`，见 [CHANGELOG.md](CHANGELOG.md)），1.0 之前接口和配置仍可能调整。
- **Docker 文件（`Dockerfile`、`docker-compose.yml`）仅做过静态校验**，尚未在真实环境完整验证镜像构建与运行。
- 对话 Agent 已对接真实 OpenAI 兼容模型（支持流式与思考过程展示），单元测试使用假模型；新建知识库会根据库名和简介自动生成系统提示词（默认库的默认文案在 `agent/service.py` 中，可按需修改）。
- 本地模型在 Apple Silicon（MPS）上日常使用；CUDA 路径代码支持但未实测；云端模型地址与名称均为示例。
- 默认拒答阈值（0.7 / 0.95）按本地 Qwen3-Reranker-0.6B 标定，换语料或换 reranker 后建议结合 Web 命中测试页和 `scripts/calibrate_rerank_threshold.py` 重新调整。
- SQLite 使用 WAL 模式，在 Docker Desktop（macOS）的绑定目录上存在已知风险，见[备份](docs/deployment.md#备份数据库ragbasedb)。

## 开发

```bash
uv sync --extra full                     # 完整版开发环境（仅组件版用 uv sync --no-dev）
uv run --extra full python tests/run_all.py  # 全部单元测试（不加载模型、不调用真实大模型）
cd web && pnpm install && pnpm dev       # 前端热更新，代理到 127.0.0.1:8000
```

详见 [docs/development.md](docs/development.md)。
