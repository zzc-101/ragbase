# NexusFlow 内部知识库 API 与部署

本服务只接受受信服务端调用。Go 根据当前成员权限生成空间头并筛选可用库，Python 在每次请求中复核资源归属。发布范围、应用撤权、历史工作流授权、计费和生成模型仍由 Go 负责。内部进程不提供 Web、MCP、默认库、问答、诊断、模型配置或资源枚举。

## 独立部署

使用 Linux 或 macOS、Python 3.12 和项目锁文件。组件版仅需安装核心依赖（不含 `torch`、本地模型、Agent、评测工具、Qdrant 和独立版前端）：运行 `uv sync --locked --no-dev` 后，按[无密钥环境示例](nexusflow.env.example)配置专用服务账号。示例中的地址和模型 ID 需要替换成实际部署值。独立版仍安装 `--extra full` 并运行 `ragbase serve`，不读取托管库。不要在两种进程间共享环境文件或挂载卷。

也可以通过 Docker 组件目标独立构建和部署：

```bash
docker build --target internal -t ragbase-internal .
# 或使用专用编排（需先准备 .env.internal 并注入 RAG_INTERNAL_TOKEN）：
docker compose -f docker-compose.internal.yml up -d --build
```

```bash
# 源码运行：在干净的服务环境中，从项目根目录启动。密钥由服务管理器注入。
set -a
. ./docs/nexusflow.env.example
set +a
: "${RAG_INTERNAL_TOKEN:?请先注入独立服务令牌}"
.venv/bin/python -m ragbase.internal
# 另一终端
curl -fsS http://127.0.0.1:18081/health
```

- 服务默认关闭，要求 `RAG_INTERNAL_ENABLED=true` 和 `RAG_INTERNAL_TOKEN`。使用独立随机高熵值，例如由密钥管理器生成的 32 字节随机数的十六进制编码。拒绝不足 16 位、空白、低多样性、常见占位值和与已注入 `RAG_API_KEY` 相同的值。仅发布到内网，跨主机应使用受保护的传输通道。不要将服务令牌给浏览器。拒绝携带 Origin 或 Sec-Fetch-Site 的业务请求。健康检查不鉴权，返回 `{"status":"ok"}`，只表示进程存活。
- `RAG_INTERNAL_ROOT` 必须是全新空目录或带 `.internal-v1` 标记的已有专用卷，使用绝对路径。不得与 `RAG_HOME`、独立版数据库、文档、知识库、向量及缓存路径重叠。只允许可信服务账号访问，禁止手工置入软链接。使用支持 SQLite WAL 和文件锁的本地持久盘。一个卷仅运行一个进程、一个 Uvicorn worker，进程对标记文件持排他锁。不要用多副本、热重载或独立版 CLI 管理该卷。
- 仅支持 `RAG_VECTOR_STORE=chroma`、`RAG_EMBEDDING_PROVIDER=openai`、`RAG_RERANKER_PROVIDER=api` 或 `none`。本地模型和 Qdrant 会拒绝启动。配置 `RAG_EMBEDDING_BASE_URL`、`RAG_EMBEDDING_MODEL`、`RAG_RERANKER_BASE_URL`、`RAG_RERANKER_MODEL`，按需注入 `RAG_EMBEDDING_API_KEY`、`RAG_RERANKER_API_KEY`。内部进程使用部署环境，避免继承独立版的 LLM 回退配置。只向模型端点发送 embeddings 与 rerank 请求。更换向量模型或维度后逐库重建。
- `RAG_INTERNAL_WORKERS` 是写任务线程数，默认 1。`RAG_INTERNAL_QUEUE` 默认 16，运行加等待上限为两者之和。同库同时只受理一次写入，忙时返回 409。`RAG_INTERNAL_READERS` 默认 4，限制在途检索。`RAG_INTERNAL_CACHE` 默认 4，限制常驻库级快照数，按最近使用顺序淘汰。正在构建的代会额外占用内存和磁盘。
- `RAG_MAX_UPLOAD_MB` 沿用独立版默认 300 MiB，示例限制为 32 MiB。建议反向代理同时限制连接、上传时间、负载和并发。`RAG_INTERNAL_TIMEOUT` 默认 15 秒，须大于 0 且小于 20，覆盖检索解析、召回和排序。超时返回后已发出的同步模型请求可能继续占用槽位，直到网络调用结束。示例把两路模型单次超时各设为 6 秒，重试设为 0。`RAG_PER_ROUTE_K` 和 `RAG_RETRIEVE_K` 默认 30 和 20。

## 请求约定

所有业务请求都带 `X-Internal-Token`、`X-Workspace-Id`。可带 `X-Trace-Id`，仅保留 1 至 64 个 ASCII 字母、数字、点、短横线或下划线，缺失、非法或与服务令牌相同则重新生成。响应头回传处理后的值。正文中如有 `workspace_id` 必须与头一致。空间、库、文档分别以 `ws_`、`kb_`、`doc_` 开头，后缀至少一个 ASCII 字母、数字、下划线或短横线，总长不超过 36。`job_` 和 `chunk_` 是不透明标识。

除 retrieve、preview 外的 POST、PATCH、DELETE 必带 `Idempotency-Key`，1 至 128 个可打印非空白 ASCII 字符。按空间、方法、路径、键去重。摘要覆盖规范化字段、文件名及文件内容 SHA-256，忽略凭证、trace 与 multipart 边界。重复请求复用资源或任务，同键异参 409。已删除标识不再分配，历史成功回执不代表资源仍存在，以 GET 对账。终态、墓碑和幂等记录当前长期保留，不自动过期。重试失败修订须换新键。GET 和 DELETE 不带正文。

除上传外，请求正文使用 JSON 对象，不接受额外字段。JSON 请求和所有成功响应上限 4 MiB，成功直接返回对象，列表为空时返回数组。时间为 UTC ISO-8601。

| 请求 | 参数与响应 |
| --- | --- |
| POST /internal/v1/kb | 201，创建库，参数与响应见下文 |
| GET /internal/v1/kb/{kb_id} | 200，库对象与生效配置 |
| PATCH /internal/v1/kb/{kb_id} | 200，仅提交 name、description、retrieval_mode 中需要修改的非空值，简介允许空字符串 |
| DELETE /internal/v1/kb/{kb_id} | 200，`{"deleted":true}`，源文件、索引和缓存均已清理 |
| POST /internal/v1/kb/{kb_id}/documents | 202，multipart 单文件，返回任务对象 |
| GET /internal/v1/kb/{kb_id}/documents/{doc_id} | 200，最新尝试，可传 `?revision=rev%232` 查询指定修订 |
| DELETE /internal/v1/kb/{kb_id}/documents/{doc_id} | 200，删除全部修订，返回 `{"deleted":true}` |
| GET /internal/v1/kb/{kb_id}/documents/{doc_id}/chunks | 200，page 从 1 起，page_size 默认 20、最大 100。返回 revision、total、items，按原文顺序，未生效时 revision 为 null |
| POST /internal/v1/kb/{kb_id}/preview | 200，传 text 和可选切片参数，按 Markdown 预览，返回 total、items、truncated，最多 20 项，每项含从 0 起的 chunk_index 和 content。不落库、不调用模型 |
| POST /internal/v1/kb/{kb_id}/rebuild | 202，传 `{}` 或 chunk_size、chunk_overlap 中的变更项，返回任务对象。切换成功后才使用新配置 |
| GET /internal/v1/jobs/{job_id} | 200，按原空间轮询任务，包括删除导致的中断 |
| POST /internal/v1/kb/retrieve | 200，单库或联合检索，返回顶层 chunks，不生成回答 |

### 库、文档与任务

```json
{"kb_id":"kb_manual","name":"产品手册","description":"售后政策","chunk_size":500,"chunk_overlap":50,"retrieval_mode":"hybrid"}
```

kb_id 和 name 必填。name 去首尾空白后 1 至 255 字，简介默认空，最多 4096 字。切片大小 100 至 2000，重叠量从 0 到大小减 1。检索模式 hybrid、vector、bm25。默认值同示例。返回创建字段和 external_collection_id、status、doc_count、chunk_count。物理标识由服务分配。状态 ready、rebuilding、error。统计只计生效文档和切片。相同 ID 不同创建参数冲突。

上传仅接收 `file`、`doc_id`、`revision`、`doc_name`。文件名须为合法纯文件名，支持 PDF、DOCX、MD、Markdown、TXT，拒绝隐藏文件、README、路径、空文件和 Word 临时文件。multipart 额外开销上限按文件上限另加 64 KiB。展示名可以重复，不能提供 URL 或存储路径。修订号为 rev# 加无前导零的正整数，新编号必须超过已受理最大编号。最高修订同内容同元数据复用任务，失败后可用新键显式重试。

```json
{"job_id":"job_demo","type":"ingest","kb_id":"kb_manual","doc_id":"doc_policy","revision":"rev#2","status":"succeeded","error_key":"","error_reason":"","created_at":"2026-12-15T08:00:00Z","finished_at":"2026-12-15T08:00:01Z","usage":{"embedding_tokens":3,"rerank_requests":0}}
```

任务 pending → running → succeeded 或 failed。完成前 finished_at 为 null。rebuild 任务的 doc_id、revision 为 null。失败原因包括 PARSE_FAILED、INDEX_FAILED、PROVIDER_UNAVAILABLE、INTERRUPTED。删除或进程中断不会隐式重跑。文档状态对应 pending、indexing、ready、failed，active_revision 始终表示可检索版本，首版成功前为 null。

```json
{"kb_id":"kb_manual","doc_id":"doc_policy","doc_name":"规则.md","revision":"rev#2","status":"failed","active_revision":"rev#1","chunk_count":0,"job_id":"job_demo","error_key":"PARSE_FAILED","error_reason":"文档解析失败"}
```

### 检索与引用

```json
{"workspace_id":"ws_a","kb_ids":["kb_manual","kb_faq"],"query":"标准版支持几天退货？","top_k":4,"score_threshold":0.65}
```

五个字段都必填。1 至 8 个不重复库，query 去首尾空白后非空，top_k 为 1 至 20，阈值为 0 至 1 的有限数值。可选 debug 布尔值，默认 false。先验证全部归属，再按库召回和 RRF 融合，按库、文档、修订及切片去重后全局精排。同分依次按库、文档、切片 ID 排序。任一库不可访问或故障时整次失败。

```json
{"refused":false,"chunks":[{"kb_id":"kb_manual","doc_id":"doc_policy","doc_name":"规则.md","revision":"rev#1","chunk_id":"chunk_demo","content":"标准版支持七天退货。","page":null,"heading_path":"退货规则","score":0.91,"vec_rank":1,"bm25_rank":1}],"score_type":"rerank","took_ms":37,"usage":{"embedding_tokens":null,"rerank_requests":1}}
```

- 页码从 1 起，无页码或章节为 null。浏览 items 包含相同引用字段，不含分数和排名。开启 debug 时 candidates 单独展示精排前的召回排名和 RRF 分值，不能用作回答依据。
- 远程精排需对全部候选返回可比较的 0 至 1 相关度，按 index 对齐，阈值相等保留。无候选返回 NO_HITS，全低于阈值返回 BELOW_THRESHOLD，均为 `{"refused":true,"chunks":[]}` 并带 reason、score_type、took_ms、usage。关闭精排时仅允许阈值 0，按所有库各路排名的倒数和全局排序，score_type 为 rrf，分数不表示概率。
- embedding_tokens 累加模型返回的 total_tokens 或 prompt_tokens，缺失为 null。未发起向量调用时为 0。rerank_requests 为本地实际发起的精排请求数。用量不代表账单。

### 失败、恢复与排查

失败统一返回 `{"error_key":"KB_NOT_FOUND","message":"资源不存在","trace_id":"req_demo","retryable":false}`。可重试错误带 `Retry-After: 1`。

| HTTP | 机器码 |
| --- | --- |
| 400、422 | INVALID_ARGUMENT、SCORE_UNAVAILABLE |
| 401、403 | INTERNAL_UNAUTHORIZED、WORKSPACE_MISMATCH |
| 404 | KB_NOT_FOUND、DOCUMENT_NOT_FOUND、JOB_NOT_FOUND，跨空间同形 |
| 409 | IDEMPOTENCY_CONFLICT、REVISION_CONFLICT、KB_BUSY，仅忙可重试 |
| 413、415 | PAYLOAD_TOO_LARGE、UNSUPPORTED_FILE_TYPE |
| 429、503、504 | CAPACITY_EXCEEDED、PROVIDER_UNAVAILABLE、INDEX_UNAVAILABLE、CLEANUP_FAILED、RETRIEVAL_TIMEOUT |
| 500 | INTERNAL_ERROR |

首次启动自动执行专用 SQLite 迁移 1 和 2，建立 libraries、requests、jobs、removed，使用 PRAGMA user_version，迁移与版本号在同一事务提交。没有旧库认领或跨库数据迁移。每个物理库下按任务保存源文件，按代保存向量、签名与 BM25 分词缓存。更新复制未变向量，重建全量向量化。新代可用后原子提交指针、配置、任务和文档状态。删除先提交墓碑，再等待在途写退出并清理。清理失败时保持不可读，按原请求重试删除。

1. 备份前停流量，等待写任务结束，停止进程，整体备份 `RAG_INTERNAL_ROOT`，包含隐藏标记、SQLite 及其附属文件、源副本和各代索引。单独保管部署配置和凭证。
2. 恢复到空的专用卷，校验所有者和权限，使用一致的模型及维度启动单实例。先检查 /health，再 GET 库、任务和生效修订，使用合成查询核对引用。启动时未终结任务转为 INTERRUPTED，清除孤立文件。索引代缺失或签名不符时可从完好的源副本 rebuild，源文件也缺失时需恢复完整备份。
3. 排查队列可执行 `sqlite3 -readonly "$RAG_INTERNAL_ROOT/internal.sqlite" "SELECT status,count(*) FROM jobs GROUP BY status"`。pending 是排队数，running 是处理中数量。按 trace_id 关联请求和任务日志，筛选 `route=/internal/v1/kb/retrieve` 的非 200 状态，配合客户端保存的 error_key 判断原因。禁止记录请求正文或鉴权头。
