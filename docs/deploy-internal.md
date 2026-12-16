# ragbase 组件版打包与线上部署指南

本文面向将 `ragbase` 以**轻量内部知识库组件**（`python -m ragbase.internal`）形态部署到线上服务器的场景。

- **运行形态**：单进程单 worker HTTP 服务（默认端口 `18081`），仅开放 `/health` 与 `/internal/v1/*`，不包含前端界面与本地深度学习模型。
- **推荐存储组合**：关系元数据与向量统一接入远程 **PostgreSQL + `pgvector`**（可与其他业务共用同一 PostgreSQL 实例，通过独立 `schema` 隔离）；本地挂载卷 `/data` 仅保存上传源文件和 BM25 缓存。
- **镜像与内存**：核心仅 34 个 Python 依赖（无 `chromadb` / `langchain` / `torch`），常规生产给容器分配 **1 GiB** 内存即可（纯 `vector` 模式或小库 **512 MiB** 起）。

---

## 1. 部署前准备

### 1.1 PostgreSQL 与 `pgvector` 扩展

如果你已有线上 PostgreSQL，可以直接共用同一个数据库，只需确保实例已安装 `pgvector` 扩展并准备一个独立 schema（例如 `ragbase_internal`）：

```sql
-- 使用管理员账号在目标库执行一次即可（组件启动时也会自动尝试执行）
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS ragbase_internal;
```

> 若业务账号无 `CREATE EXTENSION` 权限，只要管理员提前执行过 `CREATE EXTENSION vector`，组件启动时检测到 `vector` 类型已存在会自动跳过创建。

### 1.2 模型服务凭证

组件版强制使用远程向量化服务，精排可选远程 API 或关闭（`none`）：
- **Embedding（必填）**：任意 OpenAI 兼容 `/v1/embeddings` 接口（如 OpenAI、SiliconFlow、DashScope 兼容模式、火山方舟、vLLM、Xinference 等）。
- **Reranker（推荐）**：兼容 `/v1/rerank` 接口（Jina、SiliconFlow、Cohere v2、vLLM、Xinference 等）；若暂不需要精排，可设 `RAG_RERANKER_PROVIDER=none`。

---

## 2. 准备配置文件（`.env.internal`）

在项目根目录（或服务器部署目录）复制示例文件：

```bash
cp docs/nexusflow.env.example .env.internal
```

按你的线上环境修改以下**必填项**（其余保持默认即可）：

```env
# ---- 1. 服务鉴权（必填）-------------------------------------------------------
# 生成高熵随机令牌：openssl rand -hex 32
RAG_INTERNAL_TOKEN=<至少16位高熵随机字符串>

# 宿主机绑定地址与端口（docker-compose.internal.yml 读取；仅内网访问保持 127.0.0.1 或内网网卡 IP）
RAG_INTERNAL_BIND=127.0.0.1
RAG_INTERNAL_PORT=18081

# ---- 2. 远程 PostgreSQL + pgvector（必填）-------------------------------------
RAG_DB_URL=postgresql://<用户名>:<密码>@<PG主机>:5432/<数据库名>
RAG_DB_SCHEMA=ragbase_internal

# 向量库后端（组件版镜像默认仅含 pgvector 驱动，不含 chromadb）
RAG_VECTOR_STORE=pgvector
# 若向量库与关系库共用同一个 PostgreSQL + Schema，下面两项留空即可自动复用：
# RAG_PGVECTOR_URL=
# RAG_PGVECTOR_SCHEMA=

# ---- 3. 远程 Embedding 模型（必填）--------------------------------------------
RAG_EMBEDDING_PROVIDER=openai
RAG_EMBEDDING_BASE_URL=<你的向量服务API根地址，以 /v1 结尾>
RAG_EMBEDDING_API_KEY=<你的向量服务APIKey>
RAG_EMBEDDING_MODEL=<你的向量模型名>
# 可选：若服务商支持自定义维度再填，否则留空
# RAG_EMBEDDING_DIMENSIONS=1024
RAG_EMBEDDING_TIMEOUT=10
RAG_EMBEDDING_MAX_RETRIES=1

# ---- 4. 远程 Reranker 模型（可选，不用精排可设为 none）------------------------
RAG_RERANKER_PROVIDER=api
RAG_RERANKER_BASE_URL=<你的精排服务API根地址，以 /v1 结尾>
RAG_RERANKER_API_KEY=<你的精排服务APIKey>
RAG_RERANKER_MODEL=<你的精排模型名>
RAG_RERANKER_TIMEOUT=10
RAG_RERANKER_MAX_RETRIES=1

# ---- 5. 并发、缓存与上传上限（按需微调）---------------------------------------
RAG_INTERNAL_WORKERS=2
RAG_INTERNAL_QUEUE=16
RAG_INTERNAL_CACHE=8
RAG_INTERNAL_READERS=4
RAG_INTERNAL_TIMEOUT=15
RAG_MAX_UPLOAD_MB=32
```

### 关键配置注意事项

1. **不要复用独立版 `.env`**：组件版会校验 `RAG_INTERNAL_TOKEN != RAG_API_KEY`，且 `RAG_HOME` 与 `RAG_INTERNAL_ROOT` 必须是不重叠的绝对路径（`docker-compose.internal.yml` 已自动设置为 `/tmp/ragbase-runtime` 和 `/data`）。
2. **`RAG_VECTOR_STORE` 必须为 `pgvector`**：组件版 Docker 镜像（`--target internal`）只安装了 `postgres` 扩展，未打包 `chromadb`。
3. **如暂不用精排**：将 `RAG_RERANKER_PROVIDER=none` 并注释掉 `RAG_RERANKER_BASE_URL/API_KEY/MODEL`；此时调用 `/internal/v1/kb/retrieve` 时 `score_threshold` 需传 `0`。

---

## 3. 打包镜像（三选一）

项目根目录的 `Dockerfile` 为双目标构建，组件版使用 `--target internal`：

### 方式 A：直接在服务器上构建并启动（最简单）

将代码拉到服务器后，在项目根目录执行：

```bash
docker compose -f docker-compose.internal.yml up -d --build
```

### 方式 B：本地 / CI 构建后推送到镜像仓库

```bash
# 若在 Apple Silicon Mac 上为 Linux x86_64 服务器打包，加上 --platform linux/amd64
docker build --platform linux/amd64 --target internal \
  -t <你的镜像仓库>/ragbase-internal:v1.0.0 .

docker push <你的镜像仓库>/ragbase-internal:v1.0.0
```

在服务器上只需准备 `docker-compose.internal.yml` 与 `.env.internal`，把 `image:` 改成仓库地址并去掉 `build:` 段，执行：

```bash
docker compose -f docker-compose.internal.yml pull
docker compose -f docker-compose.internal.yml up -d
```

### 方式 C：离线导出压缩包传到服务器

```bash
# 本地构建并导出
docker build --platform linux/amd64 --target internal -t ragbase-internal:local .
docker save ragbase-internal:local | gzip > ragbase-internal.tar.gz

# 上传到服务器后导入并启动
scp ragbase-internal.tar.gz docker-compose.internal.yml .env.internal user@server:/srv/ragbase/
ssh user@server "cd /srv/ragbase && docker load < ragbase-internal.tar.gz && docker compose -f docker-compose.internal.yml up -d --no-build"
```

> 若希望给容器加上内存上限保护，可在 `docker-compose.internal.yml` 的 `ragbase-internal` 服务下追加 `mem_limit: 1g`。

---

## 4. 启动后验证

### 4.1 检查容器状态与健康接口

```bash
docker compose -f docker-compose.internal.yml ps
docker compose -f docker-compose.internal.yml logs --tail=50
curl -fsS 127.0.0.1:18081/health
# 预期返回：{"status":"ok"}
```

### 4.2 最小冒烟测试（建库 -> 查库 -> 删库）

```bash
set -a && source .env.internal && set +a
ADDR="127.0.0.1:${RAG_INTERNAL_PORT:-18081}"

# 1. 创建测试知识库
curl -fsS -X POST "${ADDR}/internal/v1/kb" \
  -H "X-Internal-Token: ${RAG_INTERNAL_TOKEN}" \
  -H "X-Workspace-Id: ws_smoke" \
  -H "Idempotency-Key: smoke-create-1" \
  -H "Content-Type: application/json" \
  -d '{"kb_id":"kb_smoke","name":"冒烟测试","retrieval_mode":"vector"}'

# 2. 查询知识库状态
curl -fsS "${ADDR}/internal/v1/kb/kb_smoke" \
  -H "X-Internal-Token: ${RAG_INTERNAL_TOKEN}" \
  -H "X-Workspace-Id: ws_smoke"

# 3. 清理测试知识库
curl -fsS -X DELETE "${ADDR}/internal/v1/kb/kb_smoke" \
  -H "X-Internal-Token: ${RAG_INTERNAL_TOKEN}" \
  -H "X-Workspace-Id: ws_smoke" \
  -H "Idempotency-Key: smoke-delete-1"
```

确认数据库端也已自动建表：
- 关系表位于 `RAG_DB_SCHEMA` 下：`libraries`、`jobs`、`requests`、`removed`、`ragbase_schema_versions`。
- 向量表位于 `RAG_PGVECTOR_SCHEMA`（默认同 `RAG_DB_SCHEMA`）下：`ragbase_vector_collections`、`ragbase_vectors`。

---

## 5. 运维、升级与常见问题

### 日常升级

```bash
# 拉取新镜像或重新构建后平滑重启（数据在远程 PG 与 ragbase-internal-data 卷中，不会丢失）
docker compose -f docker-compose.internal.yml up -d --build
```

### 备份策略

- **PostgreSQL**：按你现有 PG 的备份策略备份目标库（或单独备份 `RAG_DB_SCHEMA`）。
- **本地卷 `/data`（`ragbase-internal-data`）**：保存上传的原始文档与 BM25 分词缓存，建议定期备份该卷，以便重建索引时能读取原文件。

### 常见启动报错速查

| 现象 / 报错 | 原因与处理 |
| :--- | :--- |
| `内部服务未启用或服务令牌无效` | `RAG_INTERNAL_TOKEN` 为空、长度不足 16 位、包含 `change-me` 等占位词或与 `RAG_API_KEY` 相同 |
| `pgvector 模式需要配置 RAG_PGVECTOR_URL 或 RAG_DB_URL` | 启用了 `RAG_VECTOR_STORE=pgvector` 但未配置 PostgreSQL 连接串 |
| `ModuleNotFoundError: No module named 'chromadb'` | 组件版镜像不含 `chromadb`，请将 `.env.internal` 中的 `RAG_VECTOR_STORE` 改为 `pgvector` |
| `PostgreSQL 未安装 pgvector 扩展且当前账号无权自动创建` | 用 PG 管理员账号在目标库执行 `CREATE EXTENSION vector;` |
| `需要空目录或已有托管卷` | 挂载到 `/data` 的宿主机目录里混入了其他文件，换一个空目录或专用 Docker volume |
| `Resource temporarily unavailable`（文件锁冲突） | 同一个 `/data` 卷启动了多个组件容器；当前架构要求**单卷单进程单 worker** |

> 如需了解完整的内部接口协议与多租户隔离规范，参见 [docs/nexusflow-internal.md](nexusflow-internal.md)。
