"""ragbase MCP Server（JSON-RPC 2.0，兼容 MCP 2025-03-26 / 2024-11-05）。

设计：
- 零额外第三方依赖，直接复用 RAGPipeline / KBRegistry（混合检索 + 精排 + 拒答 + 邻接片段 + 书目目录 + 多知识库）。
- 挂载到 FastAPI 的 POST /mcp（Streamable HTTP），自动复用 RAG_API_KEY 鉴权和进程内已加载的模型与 BM25 快照。
- 索引未就绪时 initialize / ping / tools/list 照常响应，调用工具或读取资源时返回清晰的中文错误。
"""
import json
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from ragbase import __version__
from ragbase.config import Settings
from ragbase.kbs.store import KBNotFoundError, KBValidationError, KnowledgeBase
from ragbase.retrieval.hybrid import MODES, UnknownSourceError
from ragbase.retrieval.pipeline import RAGPipeline, retrieve_and_rerank, should_refuse

if TYPE_CHECKING:
    from ragbase.kbs.registry import KBRegistry
    from ragbase.kbs.store import KBStore

logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

# 标准 JSON-RPC 2.0 错误码
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

INDEX_UNAVAILABLE_TEXT = "知识库索引尚未就绪，请先运行 ragbase ingest 建立索引并重启服务。"

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "list_knowledge_bases",
        "description": "列出所有可用的知识库（ID、名称、简介、状态、片段数与切片参数）。多知识库场景下可先调用本工具获取 kb ID。",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "search_knowledge",
        "description": (
            "在 ragbase 私有知识库中执行混合检索（向量 + BM25 + RRF 融合 + Reranker 精排）与低分拒答判定。"
            "返回最相关的原文片段及其 chunk_id、书名、章节路径、页码和精排得分。"
            "若片段被截断，可用返回的 chunk_id 调用 get_neighbor_chunks 读取前后文。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "自包含的完整检索问题（1~1000 字）",
                },
                "kb": {
                    "type": "string",
                    "description": "可选，目标知识库 ID（可通过 list_knowledge_bases 获取）；单库时可省略",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选，限定只检索这些书名（文件名，可通过 list_documents 获取）；不传表示全部",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "可选，精排后返回的片段数（默认取服务配置 RAG_RERANK_K）",
                },
                "mode": {
                    "type": "string",
                    "enum": list(MODES),
                    "description": "可选，召回模式：hybrid（默认）、vector、bm25",
                },
                "min_score": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "可选，拒答阈值（0 表示不按得分拒答，默认取服务或库级配置）",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_neighbor_chunks",
        "description": (
            "按文档原始顺序读取指定 chunk_id 及其前后相邻片段（同文档内），用于解决切分导致的表格、公式或段落截断问题。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunk_id": {
                    "type": "string",
                    "description": "目标片段 ID（来自 search_knowledge 的返回结果）",
                },
                "kb": {
                    "type": "string",
                    "description": "可选，目标知识库 ID；单库时可省略",
                },
                "before": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "default": 1,
                    "description": "向前读取的相邻片段数（0~5，默认 1）",
                },
                "after": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "default": 1,
                    "description": "向后读取的相邻片段数（0~5，默认 1）",
                },
            },
            "required": ["chunk_id"],
        },
    },
    {
        "name": "list_documents",
        "description": "列出指定知识库中所有已入库的文档（文件名、片段数、是否有 PDF 章节书签）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kb": {
                    "type": "string",
                    "description": "可选，目标知识库 ID；单库时可省略",
                },
            },
        },
    },
]

RESOURCES_LIST: list[dict[str, Any]] = [
    {
        "uri": "ragbase://knowledge-bases",
        "name": "知识库列表",
        "description": "当前所有知识库及其状态与切片参数（JSON）",
        "mimeType": "application/json",
    },
    {
        "uri": "ragbase://documents",
        "name": "默认知识库文档列表",
        "description": "单库模式下所有已入库文档及其片段数和章节覆盖情况（JSON）",
        "mimeType": "application/json",
    },
]

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "ragbase://documents/{name}/toc",
        "name": "文档章节目录（单库兼容）",
        "description": "指定文档的去重章节路径列表（仅含书签的 PDF 有目录）",
        "mimeType": "text/plain",
    },
    {
        "uriTemplate": "ragbase://kbs/{kb}/documents",
        "name": "指定知识库文档列表",
        "description": "指定知识库（kb 为知识库 ID）下的已入库文档列表（JSON）",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "ragbase://kbs/{kb}/documents/{name}/toc",
        "name": "指定知识库文档章节目录",
        "description": "指定知识库下某文档的去重章节路径列表",
        "mimeType": "text/plain",
    },
]

PROMPTS_LIST: list[dict[str, Any]] = [
    {
        "name": "rag_grounded_answer",
        "description": "使用 ragbase 知识库严谨作答的提示词模板：先检索、必要时读前后文、先摘录依据再回答、低分拒答。",
        "arguments": [
            {
                "name": "question",
                "description": "用户要查询的问题",
                "required": True,
            },
            {
                "name": "kb",
                "description": "可选，指定知识库 ID",
                "required": False,
            },
            {
                "name": "sources",
                "description": "可选，限定检索的书名（多个用逗号分隔）",
                "required": False,
            },
        ],
    },
]


def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": error}


def _tool_text(text: str, is_error: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        result["isError"] = True
    return result


def _format_chunk_header(metadata: dict[str, Any], chunk_id: str) -> str:
    source = os.path.basename(str(metadata.get("source", "?")))
    parts = [f"《{source}》"]
    if metadata.get("heading_path"):
        parts.append(str(metadata["heading_path"]))
    page = metadata.get("page")
    if isinstance(page, int):
        parts.append(f"第{page + 1}页")
    parts.append(f"chunk_id={chunk_id}")
    score = metadata.get("rerank_score")
    if isinstance(score, (int, float)):
        parts.append(f"score={score:.4f}")
    return " | ".join(parts)


class MCPServer:
    """无状态 MCP JSON-RPC 2.0 处理器。"""

    def __init__(
        self,
        get_pipeline: Callable[[], RAGPipeline | None],
        settings: Settings,
        *,
        get_registry: Callable[[], "KBRegistry | None"] | None = None,
        get_kb_store: Callable[[], "KBStore | None"] | None = None,
    ):
        self._get_pipeline = get_pipeline
        self._settings = settings
        self._get_registry = get_registry
        self._get_kb_store = get_kb_store

    def handle_payload(self, payload: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        """处理单个 JSON-RPC 对象或批量数组；纯通知返回 None。"""
        if isinstance(payload, list):
            if not payload:
                return _err(None, INVALID_REQUEST, "批量请求不能为空")
            responses = []
            for item in payload:
                resp = self._handle_one(item)
                if resp is not None:
                    responses.append(resp)
            return responses or None
        return self._handle_one(payload)

    def _handle_one(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _err(None, INVALID_REQUEST, "无效的 JSON-RPC 2.0 请求")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return _err(msg.get("id"), INVALID_REQUEST, "缺少有效的 method 字段")

        is_notification = "id" not in msg
        req_id = msg.get("id")
        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return None if is_notification else _err(req_id, INVALID_PARAMS, "params 必须为 JSON 对象")

        if method.startswith("notifications/"):
            return None

        try:
            result = self._dispatch(method, params)
        except _RPCError as exc:
            return None if is_notification else _err(req_id, exc.code, exc.message)
        except Exception:
            logger.exception("MCP 处理失败：method=%s", method)
            return None if is_notification else _err(req_id, INTERNAL_ERROR, "MCP 服务端内部错误")

        return None if is_notification else _ok(req_id, result)

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            client_version = params.get("protocolVersion")
            version = (
                client_version
                if isinstance(client_version, str) and client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "protocolVersion": version,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": "ragbase", "version": __version__},
                "instructions": (
                    "ragbase 是私有知识库检索服务（支持多知识库）。多库场景可先调用 list_knowledge_bases 查看可用 kb，"
                    "再调用 search_knowledge 检索原文；若片段被截断则用 chunk_id 调用 get_neighbor_chunks 读取前后文；"
                    "若结果标记 refused=true，请如实告知用户知识库中未找到相关内容，不要编造。"
                ),
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS_SCHEMA}
        if method == "tools/call":
            return self._call_tool(params)
        if method == "resources/list":
            return {"resources": RESOURCES_LIST}
        if method == "resources/templates/list":
            return {"resourceTemplates": RESOURCE_TEMPLATES}
        if method == "resources/read":
            return self._read_resource(params)
        if method == "prompts/list":
            return {"prompts": PROMPTS_LIST}
        if method == "prompts/get":
            return self._get_prompt(params)
        raise _RPCError(METHOD_NOT_FOUND, f"不支持的方法：{method}")

    # ---------------------------------------------------------------- kb 解析

    def _resolve_kb_and_pipeline(
        self, kb_id: str | None
    ) -> tuple[KnowledgeBase | None, RAGPipeline | None, str | None]:
        """解析目标知识库与流水线；返回 (kb, pipeline, error_message)。"""
        kb_store = self._get_kb_store() if self._get_kb_store else None
        registry = self._get_registry() if self._get_registry else None
        if kb_store is not None and registry is not None:
            try:
                kb = kb_store.resolve(kb_id)
            except (KBNotFoundError, KBValidationError) as exc:
                return None, None, str(exc)
            if kb.status == "rebuilding":
                return kb, None, f"知识库「{kb.name}」（{kb.id}）正在重建索引，请稍后再试。"
            try:
                pipeline = registry.get_pipeline(kb, allow_empty=False)
            except Exception as exc:
                return kb, None, f"知识库「{kb.name}」加载失败：{exc}"
            if pipeline is None:
                return kb, None, INDEX_UNAVAILABLE_TEXT
            return kb, pipeline, None

        pipeline = self._get_pipeline()
        if pipeline is None:
            return None, None, INDEX_UNAVAILABLE_TEXT
        return None, pipeline, None

    # ---------------------------------------------------------------- tools

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise _RPCError(INVALID_PARAMS, "tools/call 缺少工具名 name")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise _RPCError(INVALID_PARAMS, "arguments 必须为 JSON 对象")

        if name == "list_knowledge_bases":
            return self._tool_list_knowledge_bases()
        if name == "search_knowledge":
            return self._tool_search_knowledge(arguments)
        if name == "get_neighbor_chunks":
            return self._tool_get_neighbor_chunks(arguments)
        if name == "list_documents":
            return self._tool_list_documents(arguments)
        raise _RPCError(INVALID_PARAMS, f"未知的工具：{name}")

    def _tool_list_knowledge_bases(self) -> dict[str, Any]:
        kb_store = self._get_kb_store() if self._get_kb_store else None
        registry = self._get_registry() if self._get_registry else None
        if kb_store is None:
            return _tool_text("当前为单知识库模式（默认知识库 default）。")
        kbs = kb_store.list()
        if not kbs:
            return _tool_text("当前没有任何知识库。")
        lines = [f"共 {len(kbs)} 个知识库（调用其他工具时请通过 kb 参数传入下方 ID）："]
        for kb in kbs:
            count = registry.chunk_count(kb) if registry is not None else None
            count_text = f"{count} 片段" if count is not None else "未建索引"
            desc = f" — {kb.description}" if kb.description else ""
            lines.append(
                f"- {kb.id}：《{kb.name}》[{kb.status} | {count_text} | 切片 {kb.chunk_size}/{kb.chunk_overlap}]{desc}"
            )
        return _tool_text("\n".join(lines))

    def _tool_search_knowledge(self, args: dict[str, Any]) -> dict[str, Any]:
        kb_arg = args.get("kb")
        if kb_arg is not None and not isinstance(kb_arg, str):
            return _tool_text("参数错误：kb 必须是字符串。", is_error=True)

        kb, pipeline, err = self._resolve_kb_and_pipeline(kb_arg)
        if err or pipeline is None:
            return _tool_text(err or INDEX_UNAVAILABLE_TEXT, is_error=True)

        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return _tool_text("参数错误：query 必须为非空字符串。", is_error=True)
        query = query.strip()[:1000]

        sources = args.get("sources")
        if sources is not None:
            if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
                return _tool_text("参数错误：sources 必须为书名字符串数组。", is_error=True)
            sources = list(dict.fromkeys(s.strip() for s in sources if s.strip())) or None

        registry = self._get_registry() if self._get_registry else None
        kb_cfg = registry.settings_for(kb) if (kb is not None and registry is not None) else self._settings

        top_k = args.get("top_k", kb_cfg.rerank_k)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 20):
            return _tool_text("参数错误：top_k 必须为 1~20 的整数。", is_error=True)

        mode = args.get("mode")
        if mode is not None and mode not in MODES:
            return _tool_text(f"参数错误：mode 必须是 {MODES} 之一。", is_error=True)
        effective_mode = mode or (kb.retrieval_mode if kb is not None else None)

        min_score = args.get("min_score")
        if min_score is None:
            min_score = kb_cfg.min_score
        elif not isinstance(min_score, (int, float)) or isinstance(min_score, bool) or not (0 <= min_score <= 1):
            return _tool_text("参数错误：min_score 必须是 0~1 之间的数字。", is_error=True)

        try:
            reranked, _ = retrieve_and_rerank(pipeline, query, top_k, effective_mode, sources)
        except UnknownSourceError as exc:
            return _tool_text(f"未知的书名：{exc.unknown}。可选书名：{exc.valid}", is_error=True)
        except RuntimeError as exc:
            return _tool_text(str(exc), is_error=True)

        refused = should_refuse(reranked, float(min_score))
        top_score = reranked[0].metadata.get("rerank_score") if reranked else None
        if refused:
            score_hint = (
                f"（最高精排得分 {top_score:.4f} < 拒答阈值 {min_score}）"
                if isinstance(top_score, (int, float))
                else "（未召回任何片段）"
            )
            return _tool_text(
                f"refused=true{score_hint}\n知识库中没有找到与该问题足够相关的内容。请直接告知用户未找到相关内容，不要编造。"
            )

        kb_tag = f"（kb={kb.id}）" if kb is not None else ""
        blocks = [f"共命中 {len(reranked)} 个相关片段{kb_tag}（refused=false）："]
        for i, doc in enumerate(reranked, 1):
            cid = str(doc.metadata.get("chunk_id", ""))
            header = _format_chunk_header(doc.metadata, cid)
            blocks.append(f"[{i}] {header}\n{doc.page_content}")
        return _tool_text("\n\n".join(blocks))

    def _tool_get_neighbor_chunks(self, args: dict[str, Any]) -> dict[str, Any]:
        kb_arg = args.get("kb")
        if kb_arg is not None and not isinstance(kb_arg, str):
            return _tool_text("参数错误：kb 必须是字符串。", is_error=True)

        _kb, pipeline, err = self._resolve_kb_and_pipeline(kb_arg)
        if err or pipeline is None:
            return _tool_text(err or INDEX_UNAVAILABLE_TEXT, is_error=True)

        chunk_id = args.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            return _tool_text("参数错误：chunk_id 必须为非空字符串。", is_error=True)
        chunk_id = chunk_id.strip()

        before = args.get("before", 1)
        after = args.get("after", 1)
        if (
            not isinstance(before, int)
            or isinstance(before, bool)
            or not isinstance(after, int)
            or isinstance(after, bool)
            or not (0 <= before <= 5)
            or not (0 <= after <= 5)
        ):
            return _tool_text("参数错误：before 与 after 必须是 0~5 的整数。", is_error=True)

        get_neighbors = getattr(pipeline.retriever, "get_neighbor_chunks", None)
        if get_neighbors is None:
            return _tool_text("当前检索器不支持邻接片段读取。", is_error=True)
        try:
            docs = get_neighbors(chunk_id, before=before, after=after)
        except KeyError:
            return _tool_text(f"未找到片段：{chunk_id}", is_error=True)

        lines = [f"片段 {chunk_id} 的上下文窗口（共 {len(docs)} 段，按文档原始顺序）："]
        for doc in docs:
            cid = str(doc.metadata.get("chunk_id", ""))
            tag = ">>> [目标片段]" if doc.metadata.get("is_target") else "[相邻片段]"
            header = _format_chunk_header(doc.metadata, cid)
            lines.append(f"{tag} {header}\n{doc.page_content}")
        return _tool_text("\n\n".join(lines))

    def _tool_list_documents(self, args: dict[str, Any]) -> dict[str, Any]:
        kb_arg = args.get("kb")
        if kb_arg is not None and not isinstance(kb_arg, str):
            return _tool_text("参数错误：kb 必须是字符串。", is_error=True)

        kb, pipeline, err = self._resolve_kb_and_pipeline(kb_arg)
        if err or pipeline is None:
            return _tool_text(err or INDEX_UNAVAILABLE_TEXT, is_error=True)
        catalog = pipeline.retriever.catalog()
        if not catalog:
            return _tool_text("该知识库目前没有任何已入库文档。")
        kb_label = f"「{kb.name}」（{kb.id}）" if kb is not None else ""
        lines = [f"知识库{kb_label}共 {len(catalog)} 份文档（search_knowledge 的 sources 参数请使用下方文件名）："]
        for entry in catalog:
            coverage = (
                f"，有章节（{entry['heading_chunks']}/{entry['chunk_count']}）"
                if entry.get("has_headings")
                else "，无章节书签"
            )
            lines.append(f"- {entry['name']}（{entry['chunk_count']} 个片段{coverage}）")
        return _tool_text("\n".join(lines))

    # ---------------------------------------------------------------- resources

    def _read_resource(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise _RPCError(INVALID_PARAMS, "resources/read 缺少 uri")

        if uri == "ragbase://knowledge-bases":
            kb_store = self._get_kb_store() if self._get_kb_store else None
            registry = self._get_registry() if self._get_registry else None
            items = []
            if kb_store is not None:
                for kb in kb_store.list():
                    items.append({
                        "id": kb.id,
                        "name": kb.name,
                        "description": kb.description,
                        "status": kb.status,
                        "chunk_size": kb.chunk_size,
                        "chunk_overlap": kb.chunk_overlap,
                        "chunk_count": registry.chunk_count(kb) if registry is not None else None,
                    })
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(items, ensure_ascii=False, indent=2),
                    }
                ]
            }

        if uri == "ragbase://documents":
            _kb, pipeline, err = self._resolve_kb_and_pipeline(None)
            if err or pipeline is None:
                raise _RPCError(INTERNAL_ERROR, err or INDEX_UNAVAILABLE_TEXT)
            catalog = pipeline.retriever.catalog()
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(catalog, ensure_ascii=False, indent=2),
                    }
                ]
            }

        # ragbase://kbs/{kb}/documents
        if uri.startswith("ragbase://kbs/") and uri.endswith("/documents"):
            kb_id = unquote(uri[len("ragbase://kbs/") : -len("/documents")])
            _kb, pipeline, err = self._resolve_kb_and_pipeline(kb_id)
            if err or pipeline is None:
                raise _RPCError(INTERNAL_ERROR, err or INDEX_UNAVAILABLE_TEXT)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(pipeline.retriever.catalog(), ensure_ascii=False, indent=2),
                    }
                ]
            }

        # ragbase://kbs/{kb}/documents/{name}/toc
        if uri.startswith("ragbase://kbs/") and uri.endswith("/toc"):
            rest = uri[len("ragbase://kbs/") : -len("/toc")]
            if "/documents/" in rest:
                kb_raw, name_raw = rest.split("/documents/", 1)
                kb_id = unquote(kb_raw)
                name = unquote(name_raw)
                return self._read_toc(uri, kb_id, name)

        # ragbase://documents/{name}/toc（单库兼容）
        prefix = "ragbase://documents/"
        suffix = "/toc"
        if uri.startswith(prefix) and uri.endswith(suffix):
            name = unquote(uri[len(prefix) : -len(suffix)])
            return self._read_toc(uri, None, name)

        raise _RPCError(INVALID_PARAMS, f"未知的资源 URI：{uri}")

    def _read_toc(self, uri: str, kb_id: str | None, name: str) -> dict[str, Any]:
        _kb, pipeline, err = self._resolve_kb_and_pipeline(kb_id)
        if err or pipeline is None:
            raise _RPCError(INTERNAL_ERROR, err or INDEX_UNAVAILABLE_TEXT)
        doc_toc = getattr(pipeline.retriever, "document_toc", None)
        if doc_toc is None:
            raise _RPCError(INTERNAL_ERROR, "当前检索器不支持读取目录")
        try:
            headings = doc_toc(name)
        except UnknownSourceError as exc:
            raise _RPCError(INVALID_PARAMS, f"未知的书名：{name}；可选：{exc.valid}") from exc
        text = "\n".join(headings) if headings else f"《{name}》没有可用的 PDF 章节书签。"
        return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]}

    # ---------------------------------------------------------------- prompts

    def _get_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if name != "rag_grounded_answer":
            raise _RPCError(INVALID_PARAMS, f"未知的提示词模板：{name}")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise _RPCError(INVALID_PARAMS, "arguments 必须为 JSON 对象")
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            raise _RPCError(INVALID_PARAMS, "缺少必填参数 question")
        kb_raw = arguments.get("kb")
        sources_raw = arguments.get("sources")
        hints = []
        if isinstance(kb_raw, str) and kb_raw.strip():
            hints.append(f"知识库：{kb_raw.strip()}")
        if isinstance(sources_raw, str) and sources_raw.strip():
            hints.append(f"限定书目：{sources_raw.strip()}")
        scope_hint = f"（{'，'.join(hints)}）" if hints else ""
        instruction = (
            f"请使用 ragbase 工具回答以下问题{scope_hint}：\n\n"
            f"问题：{question.strip()}\n\n"
            "要求：\n"
            "1. 先调用 search_knowledge 检索相关片段；如关键段落、表格或公式被截断，再调用 get_neighbor_chunks 读取前后文。\n"
            "2. 若检索结果返回 refused=true，请直接告知用户知识库中未找到相关内容，不要凭经验编造。\n"
            "3. 回答时先简要摘录关键依据，再组织答案，并标明出处（书名、章节与页码）。"
        )
        return {
            "description": "使用 ragbase 知识库严谨作答的引导提示词",
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": instruction},
                }
            ],
        }


class _RPCError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
