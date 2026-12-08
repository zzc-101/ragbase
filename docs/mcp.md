# MCP 接入指南

`ragbase` 内置无状态 **MCP（Model Context Protocol）服务端**（兼容协议版本 `2025-03-26` / `2024-11-05`），可让 Claude Desktop、Cursor、Windsurf、Antigravity 等支持 MCP 的客户端直接把你的私有知识库作为检索外挂，复用本地或云端已加载的 Embedding / Reranker / BM25 索引，不额外占用显存。

同时提供 **邻接片段读取** 能力（HTTP 接口 `GET /chunks/{chunk_id}/neighbors`、MCP 工具 `get_neighbor_chunks` 以及 Web 依据面板的“前后文”按钮），用于展开因切分而被截断的表格、公式或长段落。

---

## 两种接入方式

两种方式都需要先启动 HTTP 服务：

```bash
uv run ragbase serve
```

### 方式一：Streamable HTTP（推荐，支持远程或本机）

服务端直接暴露 `POST /mcp`（JSON-RPC 2.0），与普通 HTTP API 共用 `RAG_API_KEY` 鉴权（`Authorization: Bearer <key>` 或 `X-API-Key: <key>`）。

```json
{
  "mcpServers": {
    "ragbase": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer 请替换为你的RAG_API_KEY（未开启鉴权可省略headers）"
      }
    }
  }
}
```

### 方式二：stdio 桥接（`ragbase mcp`，适合仅支持 stdio 的本地客户端）

`ragbase mcp` 是一个轻量的 stdin/stdout 桥接命令，不加载模型和向量库，仅把 JSON-RPC 消息转发到运行中的 `ragbase serve`（默认按 `.env` 中的 `RAG_HOST`、`RAG_PORT` 和 `RAG_API_KEY` 自动拼接地址和密钥）。

```json
{
  "mcpServers": {
    "ragbase": {
      "command": "uv",
      "args": ["--directory", "/你的/ragbase/目录", "run", "ragbase", "mcp"]
    }
  }
}
```

命令行可选参数：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--url` | 目标 `/mcp` 地址（如连接远端服务） | `http://<RAG_HOST>:<RAG_PORT>/mcp` |
| `--api-key` | 覆盖 `.env` 中的 `RAG_API_KEY` | 读取 `RAG_API_KEY` |
| `--timeout` | 单次 MCP 请求超时（秒） | `60` |

---

## 暴露的 MCP 能力

### Tools

| 工具名 | 参数 | 说明 |
| --- | --- | --- |
| `list_knowledge_bases` | 无 | 列出所有知识库（ID、名称、简介、状态、片段数与切片参数）。多知识库场景可先调用本工具获取 `kb`。 |
| `search_knowledge` | `query`（必填）、`kb?`、`sources?`、`top_k?`（1~20）、`mode?`（`hybrid`/`vector`/`bm25`）、`min_score?`（0~1） | 执行混合检索 + 精排 + 低分拒答，返回带 `chunk_id`、书名、章节路径、页码和精排得分的原文片段。命中率不足时返回 `refused=true` 提示不要编造。 |
| `get_neighbor_chunks` | `chunk_id`（必填）、`kb?`、`before?`（0~5，默认 1）、`after?`（0~5，默认 1） | 按文档原始顺序读取目标片段及其前后相邻片段（同文档内），并标注 `>>> [目标片段]`，用于补全被切分截断的上下文。 |
| `list_documents` | `kb?` | 列出所有已入库文档的文件名、片段数与章节书签覆盖情况（供 `search_knowledge` 的 `sources` 参数使用）。 |

### Resources & Resource Templates

| URI / 模板 | MIME | 说明 |
| --- | --- | --- |
| `ragbase://knowledge-bases` | `application/json` | 当前全部知识库及其状态与切片参数。 |
| `ragbase://documents` | `application/json` | 单库模式下全部已入库文档列表（同 `GET /documents` 的书目信息）。 |
| `ragbase://documents/{name}/toc` | `text/plain` | 指定书名（`name` 为文件名，中文需 URL 编码）的去重有序 PDF 章节路径列表；无书签时返回提示文本。 |
| `ragbase://kbs/{kb}/documents` | `application/json` | 指定知识库下的文档列表。 |
| `ragbase://kbs/{kb}/documents/{name}/toc` | `text/plain` | 指定知识库下某文档的章节路径列表。 |

### Prompts

| 模板名 | 参数 | 说明 |
| --- | --- | --- |
| `rag_grounded_answer` | `question`（必填）、`sources?` | 引导客户端模型先调用 `search_knowledge`、必要时用 `get_neighbor_chunks` 展开前后文、低分拒答并带出处作答。 |

---

## 邻接片段 HTTP 接口

除 MCP 外，也可以通过 REST 接口直接读取某一片段的前后文：

```bash
curl -s "http://127.0.0.1:8000/chunks/<chunk_id>/neighbors?before=1&after=1"
```

- `before` / `after`：向前 / 向后各取多少个相邻片段，范围 `0~5`，默认 `1`。
- 返回按文档原始顺序排列的片段数组，每项包含 `chunk_id`、`chunk_index`、`text`、`source`、`page`、`heading_path`、`is_target`。
- 片段不存在返回 `404`，索引未就绪返回 `503`，开启鉴权未带密钥返回 `401`。

---

## 常见问题

- **客户端报“无法连接 ragbase 服务”**：`ragbase mcp` 是转发桥接，需先在另一个终端运行 `uv run ragbase serve`。
- **返回 401 未授权**：服务端设置了 `RAG_API_KEY`，请在 HTTP 客户端配置 `Authorization: Bearer <key>`，或给 `ragbase mcp` 传 `--api-key`（同目录 `.env` 里已有 `RAG_API_KEY` 时会自动读取）。
- **索引为空时调用工具**：`initialize`、`ping` 和 `tools/list` 仍正常响应，`tools/call` 会返回 `isError: true` 并提示先运行 `ragbase ingest`。
