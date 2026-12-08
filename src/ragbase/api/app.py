"""RAG HTTP 服务（FastAPI）：检索 /search、问答 /ask、健康检查 /health。

启动：uv run ragbase serve [--host 127.0.0.1] [--port 8000]（默认读取 RAG_HOST / RAG_PORT；也可 uv run uvicorn ragbase.api.app:app）

必须单进程（不要加 --workers）：embedding / reranker（本地模型时）/ BM25 索引都加载在本进程内，
多 worker 会让每个进程各占一份模型显存，且 MPS 模型本身不能并发推理——
并发请求由线程池接住，召回 + 精排在 pipeline.lock 内串行，大模型生成在锁外并行。

对话 Agent（POST /chat、POST /chat/stream、GET /chat/sessions、GET|DELETE /chat/sessions/{id}）见 ragbase/agent/service.py：模型按需调用知识库检索工具，
会话（消息历史、会话摘要、引用编号）按会话保存在内置 SQLite 里（启动时打开，见 ragbase/db/），重启不丢，不自动淘汰；检索仍走 pipeline.lock，同会话的请求串行。
对话 Agent 未就绪（大模型未配置 / 索引为空）时，会话列表、查看历史和删除仍然可用（直接读库），只有发消息返回 503。

文档管理（POST /documents、POST /ingest、DELETE /documents/{name}）也在本进程内完成：
入库任务在后台线程里跑（同一时刻只有一个），每个批次单独持有 pipeline.lock，批间释放，/search 可以插进来；
任务结束后重建 BM25 快照并原子替换。命令行 ragbase ingest --full（会清空整个向量库）不能和服务同时运行；本地 Qdrant 目录同一时刻也只允许一个进程打开。

评测题集与体检（Web 体检页）：题集在内置 SQLite 的 eval_questions 表里，GET|POST /eval-questions、PUT|DELETE /eval-questions/{id}、
POST /eval-questions/import、GET /eval-questions/export；POST /diagnose 在后台线程里复用已加载的流水线做 RAG 体检（不调用大模型），
GET /diagnose/jobs/{job_id} 查进度，完成后报告存进数据库：GET /diagnose/reports、GET|DELETE /diagnose/reports/{id}。
体检与入库、删除文档共用一把“忙”锁，同一时刻只能有一个，冲突回 409；体检用开始时的题目快照，运行中改题集不影响本次体检。
题集和报告接口不依赖对话 Agent / 流水线，大模型未配置或索引为空时照常可用。

接口鉴权：设置 RAG_API_KEY 后，除前端页面 / 静态资源、/docs、/openapi.json 和精简版 /health 外，所有接口都要带
Authorization: Bearer <key>（或 X-API-Key）；默认拒绝 + 显式公开白名单，见 ragbase/api/auth.py。RAG_CORS_ORIGINS 配置跨域来源。

Web 界面：web/ 目录是前端工程，pnpm build 后产物在 web/dist（RAG_WEB_DIST 可改），本服务在同一端口托管它：
/assets/* 是静态资源，/、/library、/diagnose、/c/{session_id} 返回 index.html（前端路由）；API 路由不受影响。
"""
import asyncio
import inspect
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Path as PathParam, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ragbase.api.auth import (
    NO_AUTH_EXPOSED_WARNING,
    UNAUTHORIZED_DETAIL,
    is_authenticated,
    is_health,
    is_loopback_host,
    is_public,
)
from ragbase.api.schemas import (
    SESSION_ID_PATTERN,
    AskRequest,
    AskResponse,
    ChatRequest,
    ChatResponse,
    ChunkPreviewRequest,
    ChunkPreviewResponse,
    DeleteResponse,
    DiagnoseJobResponse,
    DiagnoseRequest,
    DocumentChunkItem,
    DocumentChunksResponse,
    DocumentInfo,
    DocumentsResponse,
    ErrorResponse,
    HealthResponse,
    JobResponse,
    KBEffectiveConfig,
    KnowledgeBaseCreate,
    KnowledgeBaseDeleteResponse,
    KnowledgeBaseInfo,
    KnowledgeBaseListResponse,
    KnowledgeBaseUpdate,
    KnowledgeBaseUpdateResponse,
    LLMModelCreate,
    LLMModelDeleteResponse,
    LLMModelInfo,
    LLMModelListResponse,
    LLMModelTestResponse,
    LLMModelUpdate,
    LivenessResponse,
    ModelInfo,
    NeighborsResponse,
    QuestionCreate,
    QuestionDeleteResponse,
    QuestionImportRequest,
    QuestionImportResponse,
    QuestionListResponse,
    QuestionResponse,
    QuestionUpdate,
    QuestionValidationResponse,
    ReportDeleteResponse,
    ReportListResponse,
    ReportResponse,
    SearchRequest,
    SearchResponse,
    SessionDeleteResponse,
    SessionListResponse,
    SessionResponse,
    SystemConfigResponse,
    SystemRetrievalDefaults,
    UploadResponse,
    to_chunk,
    to_citation,
    to_neighbor_chunk,
)
from ragbase.agent.service import (
    ChatService,
    build_chat_service,
    delete_session_offline,
    make_system_prompt,
    read_session_history,
)
from ragbase.agent.store import ChatStore
from ragbase.config import Settings, get_settings
from ragbase.db import Database, open_database
from ragbase.diagnostics import dedupe_questions, run_diagnosis
from ragbase.diagnostics_jobs import DiagnoseJob, DiagnoseJobManager, RequestCounter
from ragbase.diagnostics_reports import ReportStore
from ragbase.evaluation.questions import QuestionStore, QuestionValidationError
from ragbase.index_info import IndexRecorder
from ragbase.ingest.parser import LEGACY_EXTS, SUPPORTED_EXTS, sanitize_filename
from ragbase.ingest.jobs import BusyLock, IngestJobManager, JobRunningError, progress_handler
from ragbase.ingest.service import delete_document, preview_chunks, rebuild_index, run_ingest
from ragbase.kbs import (
    DEFAULT_KB_ID,
    KBConflictError,
    KBNotFoundError,
    KBRegistry,
    KBStore,
    KBValidationError,
    KnowledgeBase,
    ensure_kb_layout,
)
from ragbase.logging_setup import request_id_var, setup_logging
from ragbase.ingest.common import collection_count
from ragbase.llm.factory import create_chat_model_from_config
from ragbase.llm.store import (
    ENV_MODEL_ID,
    LLMModelConflictError,
    LLMModelNotFoundError,
    LLMModelRecord,
    LLMModelStore,
    LLMModelValidationError,
    mask_api_key,
)
from ragbase.mcp.server import MCPServer, PARSE_ERROR
from ragbase.retrieval.hybrid import UnknownSourceError
from ragbase.retrieval.pipeline import GenerationError, RAGPipeline, ask, build_pipeline, retrieve_and_rerank, should_refuse

logger = logging.getLogger(__name__)

INDEX_MISSING_MESSAGE = "索引不存在或为空，请先运行 ragbase ingest --full"
LLM_MISSING_MESSAGE = (
    "大模型未配置：请在 .env 中设置 RAG_LLM_API_KEY、RAG_LLM_MODEL 和 RAG_LLM_BASE_URL（旧的 ARK_* 变量同样有效）"
)
WEB_MISSING_HINT = "前端未构建：cd web && pnpm install && pnpm build"
LLM_FAILED_MESSAGE = "大模型调用失败，请稍后重试"
LLM_TIMEOUT_MESSAGE = "大模型响应超时，请稍后重试"
INTERNAL_ERROR_MESSAGE = "服务内部错误"
INGEST_UNAVAILABLE_MESSAGE = "索引不存在或为空，服务无法在线入库：请先运行 ragbase ingest 建立索引，再重启服务"
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 上传流式写盘的块大小
UPLOAD_SLACK_BYTES = 64 * 1024  # Content-Length 比文件上限多出的 multipart 边界 / 字段开销

ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    422: "validation_error",
    502: "llm_error",
    504: "llm_timeout",
    503: "service_unavailable",
}
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # 只接受安全字符，避免日志注入


def default_pipeline_factory(settings: Settings) -> RAGPipeline:
    """真实流水线：加载本地模型；BM25 索引始终构建，以便按请求切换召回模式。"""
    pipeline, _ = build_pipeline(settings=settings, build_bm25=True)
    return pipeline


def default_chat_factory(pipeline: RAGPipeline, settings: Settings, db: Database | None = None) -> ChatService | None:
    """真实对话 Agent：会话持久化到 db；大模型未配置时为 None（/chat 返回 503）。"""
    return build_chat_service(pipeline, settings, db=db)


def _make_chat_service(chat_factory, pipeline: RAGPipeline, settings: Settings, db: Database) -> ChatService | None:
    """调用 chat_factory：能接收 db 参数（命名为 db，或带 **kwargs）的工厂收到 db=…，旧的 (pipeline, settings) 两参数工厂照旧调用。"""
    try:
        parameters = inspect.signature(chat_factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "db" in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return chat_factory(pipeline, settings, db=db)
    return chat_factory(pipeline, settings)


def default_ingest_fn(
    pipeline: RAGPipeline,
    settings: Settings,
    progress,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
):
    """真实入库：向量化用流水线里同一个 embedding（本地模型或云端 API），每个批次持 pipeline.lock；同时登记索引的 embedding 签名。"""
    store = pipeline.retriever.store
    recorder = IndexRecorder(settings, store)
    kwargs = {}
    if chunk_size is not None:
        kwargs["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        kwargs["chunk_overlap"] = chunk_overlap
    return run_ingest(
        settings.data_dir,
        store,
        recorder.wrap(pipeline.embeddings.embed_documents),
        settings.meta_file,
        lock=pipeline.lock,
        progress=progress,
        before_write=recorder.begin,
        **kwargs,
    )


def _error_response(status_code: int, detail: str, headers: dict | None = None) -> JSONResponse:
    error = ERROR_CODES.get(status_code, "internal_error" if status_code >= 500 else "http_error")
    return JSONResponse(status_code=status_code, content={"error": error, "detail": detail}, headers=headers)


def _validation_detail(exc: RequestValidationError) -> str:
    """只拼字段路径和原因，不回显用户输入。"""
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"] if item != "body")
        parts.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "; ".join(parts)


def _device_text(settings: Settings) -> str:
    """流水线未就绪时 /health 显示的设备：全云端没有本地设备。"""
    return settings.device if settings.uses_local_models else "cloud"


def _bm25_ready(pipeline: RAGPipeline) -> bool:
    return bool(getattr(pipeline.retriever, "bm25_ready", False))


def _get_pipeline(request: Request) -> RAGPipeline:
    pipeline = request.app.state.pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail=INDEX_MISSING_MESSAGE)
    return pipeline


def _check_mode(pipeline: RAGPipeline, mode: str | None, settings: Settings) -> None:
    """请求用到 BM25 的模式时，确认索引已构建。"""
    effective = mode or settings.mode
    if effective != "vector" and not _bm25_ready(pipeline):
        raise HTTPException(status_code=400, detail=f"服务未构建 BM25 索引，不支持 mode={effective}")


def _generation_http_error(exc: GenerationError) -> HTTPException:
    """大模型失败 -> 与 /ask 相同的状态码：超时 504，其余 502（完整异常只进日志，响应里只给固定提示）。"""
    if exc.timeout:
        return HTTPException(status_code=504, detail=LLM_TIMEOUT_MESSAGE)
    return HTTPException(status_code=502, detail=LLM_FAILED_MESSAGE)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _score_text(score: float | None) -> str:
    return "-" if score is None else f"{score:.4f}"


def _check_sources(pipeline: RAGPipeline, sources: list[str] | None) -> list[str] | None:
    """校验 sources 里的书名都在索引里；空 / 缺省表示不过滤。未知书名返回 400 并列出可选项。"""
    if not sources:
        return None
    names = list(dict.fromkeys(sources))
    valid = [document["name"] for document in pipeline.retriever.catalog()]
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"未知的书名 {unknown}；可选：{valid}（见 GET /documents）",
        )
    return names


def _sources_log(sources: list[str] | None) -> str:
    return f" sources={len(sources)}" if sources else ""


def _iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def _save_upload(upload: UploadFile, directory: Path, max_bytes: int, limit_mb: int) -> Path:
    """把上传内容流式写到数据目录下的隐藏临时文件（不整体读进内存），超限 / 为空则删除并报错。"""
    temporary = directory / f".upload-{uuid.uuid4().hex}.tmp"  # 以 . 开头：list_documents 不会把它当文档
    size = 0
    try:
        with open(temporary, "wb") as out:
            while chunk := upload.file.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail=f"文件超过大小上限 {limit_mb} MB")
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="上传的文件为空")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def create_app(pipeline_factory=None, settings: Settings | None = None, ingest_fn=None, chat_factory=None) -> FastAPI:
    """应用工厂。pipeline_factory(settings) -> RAGPipeline、ingest_fn(pipeline, settings, progress) -> IngestResult、
    chat_factory(pipeline, settings[, db=Database]) -> ChatService | None（声明了 db 参数的工厂会收到应用打开的数据库，用它持久化会话），
    测试里可注入假实现避免加载模型 / 真实入库 / 调用大模型。"""
    settings = settings or get_settings()
    custom_pipeline_factory = pipeline_factory
    ingest_fn = ingest_fn or default_ingest_fn
    custom_chat_factory = chat_factory
    setup_logging(settings.log_level)
    max_upload_bytes = settings.max_upload_mb * 1024 * 1024
    api_key = settings.api_key  # None = 鉴权关闭
    busy = BusyLock()  # 兼容默认锁；多库模式下优先使用每库独立的 registry.busy_lock(kb.id)
    jobs = IngestJobManager(busy)
    diagnose_jobs = DiagnoseJobManager(busy)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = None
        app.state.chat = None
        ensure_kb_layout(settings)
        app.state.db = db = open_database(settings)  # 目录不可写 / 文件损坏时抛 DatabaseError（中文说明），服务不启动
        app.state.kb_store = kb_store = KBStore(db)
        app.state.llm_store = llm_store = LLMModelStore(db)
        app.state.chat_store = ChatStore(db)
        app.state.question_store = QuestionStore(db)
        app.state.report_store = ReportStore(db)
        registry = KBRegistry(
            settings,
            db,
            kb_store,
            llm_store=llm_store,
            pipeline_factory=custom_pipeline_factory,
            chat_factory=custom_chat_factory,
            count_fn=lambda s: collection_count(s),
        )
        app.state.registry = registry
        try:
            registry.warm_existing()
            app.state.pipeline = registry.get_cached_pipeline(DEFAULT_KB_ID)
            default_kb = kb_store.get(DEFAULT_KB_ID)
            if default_kb is not None and app.state.pipeline is not None:
                app.state.chat = registry.get_chat(default_kb)
            app.state.model_load_seconds = registry.model_load_seconds
            yield
        finally:
            registry.close()
            db.close()

    app = FastAPI(title="RAG 服务", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.pipeline = None
    app.state.chat = None
    app.state.db = None
    app.state.kb_store = None
    app.state.llm_store = None
    app.state.registry = None
    app.state.chat_store = None
    app.state.question_store = None
    app.state.report_store = None
    app.state.jobs = jobs
    app.state.diagnose_jobs = diagnose_jobs
    app.state.chat_requests = RequestCounter()
    app.state.model_load_seconds = 0.0

    def _reject_oversized_upload(request: Request):
        """POST /documents 的 Content-Length 明显超限时，不等整个请求体传完就拒绝（精确大小在写盘时再校验）。"""
        if request.method == "POST" and request.url.path == "/documents":
            length = request.headers.get("content-length", "")
            if length.isdigit() and int(length) > max_upload_bytes + UPLOAD_SLACK_BYTES:
                return _error_response(413, f"文件超过大小上限 {settings.max_upload_mb} MB")
        return None

    def _check_auth(request: Request):
        """接口鉴权（默认拒绝）：公开白名单之外的请求必须带有效密钥，否则 401；放在读请求体之前，所以未鉴权的上传 / 流式请求不会被处理。
        /health 总是放行，但把 request.state.authenticated 交给路由决定返回精简还是完整内容。不记录请求头里的任何值。"""
        request.state.authenticated = is_authenticated(request.headers, api_key)
        if request.state.authenticated or is_public(request.method, request.url.path) or is_health(
            request.method, request.url.path
        ):
            return None
        return _error_response(401, UNAUTHORIZED_DETAIL, headers={"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """请求 ID（沿用或生成 X-Request-ID 并回写）+ 接口鉴权 + 每个请求一行访问日志 + 兜底未处理异常。"""
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        request.state.log_extra = ""
        start = time.perf_counter()
        try:
            try:
                response = _check_auth(request) or _reject_oversized_upload(request) or await call_next(request)
            except Exception:
                logger.exception("未处理的异常：%s %s", request.method, request.url.path)
                response = _error_response(500, INTERNAL_ERROR_MESSAGE)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "%s %s -> %d %.1fms%s",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - start) * 1000,
                request.state.log_extra,
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        return _error_response(exc.status_code, str(exc.detail), exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return _error_response(422, _validation_detail(exc))

    @app.exception_handler(QuestionValidationError)
    async def question_validation_handler(request: Request, exc: QuestionValidationError):
        """题集校验失败 -> 422：统一错误格式 {error, detail} 之外多一个逐题错误列表 errors（与上面的 RequestValidationError 处理器互不影响）。"""
        errors = exc.errors
        shown = "；".join(str(QuestionValidationError([error])) for error in errors[:3])
        detail = f"题集校验未通过（共 {len(errors)} 处）：{shown}" + ("……" if len(errors) > 3 else "")
        return JSONResponse(status_code=422, content={"error": "validation_error", "detail": detail, "errors": errors})

    error_models = {code: {"model": ErrorResponse} for code in (400, 401, 404, 409, 413, 422, 502, 503, 504)}
    question_error_models = {**error_models, 422: {"model": QuestionValidationResponse}}

    if settings.cors_origins:  # 最后添加 = 最外层：预检请求不经过鉴权，401 等响应也带 CORS 头
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["Authorization", "X-API-Key", "Content-Type"],
            expose_headers=["X-Request-ID"],
            allow_credentials=False,  # 密钥走请求头，不依赖 cookie
        )

    def _resolve_kb(request: Request, kb_id: str | None) -> KnowledgeBase:
        try:
            return request.app.state.kb_store.resolve(kb_id)
        except KBNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KBValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _require_kb_not_rebuilding(kb: KnowledgeBase) -> None:
        if kb.status == "rebuilding":
            raise HTTPException(status_code=409, detail=f"知识库「{kb.name}」（{kb.id}）正在重建索引，请稍后再试")

    def _kb_pipeline(request: Request, kb: KnowledgeBase, *, allow_empty: bool = False) -> RAGPipeline:
        _require_kb_not_rebuilding(kb)
        registry: KBRegistry = request.app.state.registry
        try:
            pipeline = registry.get_pipeline(kb, allow_empty=allow_empty)
        except Exception as exc:
            logger.exception("加载知识库 %s 流水线失败", kb.id)
            raise HTTPException(status_code=503, detail=f"知识库「{kb.name}」加载失败：{exc}") from exc
        if pipeline is None:
            raise HTTPException(status_code=503, detail=INGEST_UNAVAILABLE_MESSAGE if allow_empty else INDEX_MISSING_MESSAGE)
        return pipeline

    def _kb_info(request: Request, kb: KnowledgeBase) -> KnowledgeBaseInfo:
        registry: KBRegistry = request.app.state.registry
        kb_cfg = registry.settings_for(kb)
        return KnowledgeBaseInfo(
            id=kb.id,
            name=kb.name,
            description=kb.description,
            collection=kb.collection,
            chunk_size=kb.chunk_size,
            chunk_overlap=kb.chunk_overlap,
            retrieval_mode=kb.retrieval_mode,
            rerank_k=kb.rerank_k,
            min_score=kb.min_score,
            context_min_score=kb.context_min_score,
            system_prompt=kb.system_prompt,
            effective=KBEffectiveConfig(
                retrieval_mode=kb_cfg.mode,
                rerank_k=kb_cfg.rerank_k,
                min_score=kb_cfg.min_score,
                context_min_score=kb_cfg.context_min_score,
                default_system_prompt=make_system_prompt(kb.name, kb.description),
            ),
            status=kb.status,
            last_error=kb.last_error,
            chunk_count=registry.chunk_count(kb),
            created_at=kb.created_at,
            updated_at=kb.updated_at,
        )

    # ------------------------------------------------------------------ 知识库管理

    @app.get("/knowledge-bases", response_model=KnowledgeBaseListResponse, responses=error_models)
    def list_knowledge_bases(request: Request):
        """列出全部知识库及其状态、片段数与切片参数。"""
        kbs = request.app.state.kb_store.list()
        return KnowledgeBaseListResponse(items=[_kb_info(request, kb) for kb in kbs])

    @app.post("/knowledge-bases", status_code=201, response_model=KnowledgeBaseInfo, responses=error_models)
    def create_knowledge_base(body: KnowledgeBaseCreate, request: Request):
        """新建一个独立知识库并创建其数据目录。"""
        try:
            kb = request.app.state.kb_store.create(
                name=body.name,
                kb_id=body.id,
                description=body.description,
                chunk_size=body.chunk_size,
                chunk_overlap=body.chunk_overlap,
                retrieval_mode=body.retrieval_mode,
                rerank_k=body.rerank_k,
                min_score=body.min_score,
                context_min_score=body.context_min_score,
                system_prompt=body.system_prompt,
            )
        except KBValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KBConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        kb_cfg = request.app.state.registry.settings_for(kb)
        kb_cfg.data_dir.mkdir(parents=True, exist_ok=True)
        return _kb_info(request, kb)

    @app.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseInfo, responses=error_models)
    def get_knowledge_base(kb_id: str, request: Request):
        kb = _resolve_kb(request, kb_id)
        return _kb_info(request, kb)

    @app.patch("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseUpdateResponse, responses=error_models)
    def update_knowledge_base(kb_id: str, body: KnowledgeBaseUpdate, request: Request):
        """修改知识库名称、描述、切片参数或阈值覆盖；改切片参数返回 rebuild_required=true，不自动重建。"""
        fields_set = body.model_fields_set
        try:
            kb, rebuild_required = request.app.state.kb_store.update(
                kb_id,
                name=body.name if "name" in fields_set else None,
                description=body.description if "description" in fields_set else None,
                chunk_size=body.chunk_size if "chunk_size" in fields_set else None,
                chunk_overlap=body.chunk_overlap if "chunk_overlap" in fields_set else None,
                retrieval_mode=body.retrieval_mode if "retrieval_mode" in fields_set else None,
                rerank_k=body.rerank_k if "rerank_k" in fields_set else None,
                min_score=body.min_score if "min_score" in fields_set else None,
                context_min_score=body.context_min_score if "context_min_score" in fields_set else None,
                system_prompt=body.system_prompt if "system_prompt" in fields_set else None,
                clear_retrieval_mode=("retrieval_mode" in fields_set and body.retrieval_mode is None),
                clear_rerank_k=("rerank_k" in fields_set and body.rerank_k is None),
                clear_min_score=("min_score" in fields_set and body.min_score is None),
                clear_context_min_score=("context_min_score" in fields_set and body.context_min_score is None),
                clear_system_prompt=(
                    "system_prompt" in fields_set and (body.system_prompt is None or not body.system_prompt.strip())
                ),
            )
        except KBNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KBValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KBConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        request.app.state.registry.invalidate_chat(kb.id)
        info = _kb_info(request, kb)
        return KnowledgeBaseUpdateResponse(**info.model_dump(), rebuild_required=rebuild_required)

    @app.delete("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseDeleteResponse, responses=error_models)
    def delete_knowledge_base(
        kb_id: str,
        request: Request,
        confirm: str = Query(..., description="二次确认：必须与该知识库名称一致"),
    ):
        """删除知识库及其所有文档、索引、会话、题集与体检报告（不能删除最后一个知识库）。"""
        kb = _resolve_kb(request, kb_id)
        if confirm != kb.name:
            raise HTTPException(status_code=400, detail=f"确认名称不匹配：请传入 confirm={kb.name}")
        try:
            request.app.state.registry.delete_kb(kb)
        except JobRunningError as exc:
            raise HTTPException(status_code=409, detail=f"{exc}，请稍后再删除") from exc
        except KBConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return KnowledgeBaseDeleteResponse(id=kb.id, deleted=True)

    @app.post("/knowledge-bases/{kb_id}/chunk-preview", response_model=ChunkPreviewResponse, responses=error_models)
    def chunk_preview(kb_id: str, body: ChunkPreviewRequest, request: Request):
        """只读切片预览：对库内单个文档按指定参数执行解析、清洗、切分，不向量化、不写索引、不加载模型。"""
        kb = _resolve_kb(request, kb_id)
        if body.chunk_overlap >= body.chunk_size:
            raise HTTPException(status_code=400, detail="chunk_overlap 必须小于 chunk_size")
        kb_cfg = request.app.state.registry.settings_for(kb)
        try:
            result = preview_chunks(
                kb_cfg.data_dir,
                document=body.document,
                chunk_size=body.chunk_size,
                chunk_overlap=body.chunk_overlap,
                sample_limit=body.sample_limit,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ChunkPreviewResponse(**result)

    @app.post("/knowledge-bases/{kb_id}/rebuild", status_code=202, response_model=JobResponse, responses=error_models)
    def rebuild_knowledge_base(kb_id: str, request: Request):
        """清空并按当前库级切片参数全量重建该知识库索引（重建期间该库返回 409，其他库不受影响）。"""
        kb = _resolve_kb(request, kb_id)
        _require_kb_not_rebuilding(kb)
        registry: KBRegistry = request.app.state.registry
        kb_cfg = registry.settings_for(kb)
        kb_cfg.data_dir.mkdir(parents=True, exist_ok=True)
        pipeline = _kb_pipeline(request, kb, allow_empty=True)
        kb_store: KBStore = request.app.state.kb_store

        def run(job):
            handler = progress_handler(job)
            kb_store.set_status(kb.id, "rebuilding", None)
            try:
                store = pipeline.retriever.store
                recorder = IndexRecorder(kb_cfg, store)
                result = rebuild_index(
                    kb_cfg.data_dir,
                    store,
                    recorder.wrap(pipeline.embeddings.embed_documents),
                    kb_cfg.meta_file,
                    index_info_path=kb_cfg.index_info_path,
                    lock=pipeline.lock,
                    progress=handler,
                    before_write=recorder.begin,
                    chunk_size=kb.chunk_size,
                    chunk_overlap=kb.chunk_overlap,
                )
                job.update(current_file="重建 BM25 索引")
                pipeline.retriever.refresh()
                if result.failed_files:
                    details = "; ".join(f"{name}: {reason}" for name, reason in result.failed_files.items())
                    raise RuntimeError(f"{len(result.failed_files)} 个文件重建失败：{details}")
            except Exception as exc:
                kb_store.set_status(kb.id, "error", str(exc) or type(exc).__name__)
                raise
            else:
                kb_store.set_status(kb.id, "ready", None)
                registry.invalidate_chat(kb.id)

        try:
            job = jobs.start(run, kb_id=kb.id, busy=registry.busy_lock(kb.id), kind="rebuild")
        except JobRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JobResponse(**job.to_dict())

    @app.get("/health", response_model=HealthResponse | LivenessResponse)
    def health(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """服务状态：索引 / 模型都就绪才是 ok；索引缺失时服务仍可启动，这里报告 not_ready。
        启用鉴权后，没有有效密钥只返回 {status, auth_required}（存活探针用），有效密钥才返回完整内容。"""
        registry: KBRegistry = request.app.state.registry
        kb_store: KBStore = request.app.state.kb_store
        target_kb = kb_store.get(kb) if kb else (kb_store.get(DEFAULT_KB_ID) or (kb_store.list()[0] if kb_store.list() else None))
        if kb and target_kb is None:
            raise HTTPException(status_code=404, detail=f"知识库不存在：{kb}")
        pipeline = registry.get_cached_pipeline(target_kb.id) if target_kb is not None else None
        if target_kb is not None and pipeline is None and target_kb.status == "ready":
            try:
                pipeline = registry.get_pipeline(target_kb, allow_empty=False)
            except Exception:
                pipeline = None
        if not request.state.authenticated:
            return LivenessResponse(status="ok" if pipeline is not None else "not_ready", auth_required=True)
        count = registry.chunk_count(target_kb) if target_kb is not None else None
        retriever = pipeline.retriever if pipeline is not None else None
        chat_ready = False
        if target_kb is not None and pipeline is not None and target_kb.status == "ready":
            chat_ready = registry.get_chat(target_kb) is not None
        return HealthResponse(
            status="ok" if pipeline is not None and count and target_kb is not None and target_kb.status == "ready" else "not_ready",
            chunk_count=count,
            bm25_ready=pipeline is not None and _bm25_ready(pipeline),
            bm25_built_at=_iso(getattr(retriever, "bm25_built_at", None)),
            bm25_chunk_count=getattr(retriever, "bm25_chunk_count", None),
            device=(pipeline.device if pipeline is not None and pipeline.device else _device_text(settings)),
            embedding=ModelInfo(provider=settings.embedding_provider, model=settings.embedding_model),
            reranker=ModelInfo(
                provider=settings.reranker_provider,
                model=None if settings.reranker_provider == "none" else settings.reranker_model,
            ),
            mode=settings.mode,
            llm_configured=(
                (pipeline.answer_chain is not None if pipeline is not None else settings.llm_configured)
                or request.app.state.llm_store.has_any()
            ),
            vector_store=settings.vector_store,
            llm_protocol=settings.llm_protocol,
            llm_model=settings.llm_model,
            agent_ready=chat_ready,
            auth_required=api_key is not None,
            kb_id=target_kb.id if target_kb is not None else None,
            models_loaded=registry.models_loaded,
        )

    @app.post(
        "/search",
        response_model=SearchResponse,
        response_model_exclude_unset=True,  # 未请求 candidates 时整个字段不出现
        responses=error_models,
    )
    def search(body: SearchRequest, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """召回 + 精排，不调用大模型。"""
        target_kb = _resolve_kb(request, kb)
        kb_cfg = request.app.state.registry.settings_for(target_kb)
        pipeline = _kb_pipeline(request, target_kb)
        effective_mode = body.mode or target_kb.retrieval_mode
        _check_mode(pipeline, effective_mode, kb_cfg)
        sources = _check_sources(pipeline, body.sources)
        min_score = kb_cfg.min_score if body.min_score is None else body.min_score
        start = time.perf_counter()
        reranked, candidates = retrieve_and_rerank(
            pipeline, body.query, body.top_k or kb_cfg.rerank_k, effective_mode, sources
        )
        refused = should_refuse(reranked, min_score)
        top_score = reranked[0].metadata["rerank_score"] if reranked else None
        request.state.log_extra = f" kb={target_kb.id} refused={refused} top_score={_score_text(top_score)}" + _sources_log(sources)
        extra = {}
        if body.include_candidates:
            extra["candidates"] = [to_chunk(rank, doc) for rank, doc in enumerate(candidates, 1)]
        return SearchResponse(
            refused=refused,
            top_score=top_score,
            chunks=[to_chunk(rank, doc) for rank, doc in enumerate(reranked, 1)],
            took_ms=round((time.perf_counter() - start) * 1000, 1),
            **extra,
        )

    @app.post("/ask", response_model=AskResponse, responses=error_models)
    def ask_question(body: AskRequest, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """召回 + 精排 + 大模型生成；得分过低时拒答且不调用大模型。"""
        target_kb = _resolve_kb(request, kb)
        kb_cfg = request.app.state.registry.settings_for(target_kb)
        pipeline = _kb_pipeline(request, target_kb)
        if pipeline.answer_chain is None:
            raise HTTPException(status_code=503, detail=LLM_MISSING_MESSAGE)
        effective_mode = body.mode or target_kb.retrieval_mode
        _check_mode(pipeline, effective_mode, kb_cfg)
        sources = _check_sources(pipeline, body.sources)
        start = time.perf_counter()
        try:
            result = ask(
                pipeline,
                body.query,
                rerank_k=kb_cfg.rerank_k,
                min_score=kb_cfg.min_score if body.min_score is None else body.min_score,
                context_min_score=(
                    kb_cfg.context_min_score if body.context_min_score is None else body.context_min_score
                ),
                mode=effective_mode,
                sources=sources,
            )
        except GenerationError as exc:
            logger.exception("大模型调用失败")
            if exc.timeout:
                raise HTTPException(status_code=504, detail=LLM_TIMEOUT_MESSAGE) from exc
            raise HTTPException(status_code=502, detail=LLM_FAILED_MESSAGE) from exc
        request.state.log_extra = (
            f" kb={target_kb.id} refused={result.refused} top_score={_score_text(result.top_score)}" + _sources_log(sources)
        )
        return AskResponse(
            answer=result.answer,
            evidence=result.evidence,
            refused=result.refused,
            top_score=result.top_score,
            citations=[to_citation(n, doc) for n, doc in enumerate(result.docs, 1)],
            took_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    def _get_chat_for_request(
        request: Request,
        kb_id: str | None,
        session_id: str | None = None,
        model_id: str | None = None,
    ) -> tuple[KnowledgeBase, RAGPipeline, ChatService]:
        # 已有会话优先从会话行推断所属库，避免多轮追问跨库漂移
        inferred_kb = kb_id
        if session_id and not inferred_kb:
            inferred_kb = request.app.state.chat_store.get_kb_id(session_id)
        target_kb = _resolve_kb(request, inferred_kb)
        pipeline = _kb_pipeline(request, target_kb)
        try:
            service = request.app.state.registry.get_chat(target_kb, model_id=model_id)
        except LLMModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if service is None:
            raise HTTPException(status_code=503, detail=LLM_MISSING_MESSAGE)
        return target_kb, pipeline, service

    @app.post("/chat", response_model=ChatResponse, responses=error_models)
    def chat(body: ChatRequest, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """多轮对话：Agent 按需调用知识库工具（检索 / 列书目）后回答；session_id 相同的请求共享历史，同会话的请求串行处理。"""
        request.app.state.chat_requests.increment()
        target_kb, pipeline, service = _get_chat_for_request(request, kb, body.session_id, model_id=body.model_id)
        sources = _check_sources(pipeline, body.sources)
        session_id = body.session_id or uuid.uuid4().hex
        start = time.perf_counter()
        try:
            result = service.chat(session_id, body.message, sources)
        except GenerationError as exc:
            logger.exception("对话模型调用失败")
            raise _generation_http_error(exc) from exc
        request.state.log_extra = f" kb={target_kb.id} session={session_id} tools={len(result.tool_calls)}" + _sources_log(sources)
        return ChatResponse(
            session_id=session_id,
            answer=result.answer,
            citations=[to_citation(n, doc) for n, doc in result.citations],
            tool_calls=result.tool_calls,
            took_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @app.post("/chat/stream", responses={**error_models, 200: {"content": {"text/event-stream": {}}}})
    def chat_stream(body: ChatRequest, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """同 /chat，但以 Server-Sent Events 流式返回。事件：session、tool_call、token、citations、done、error。"""
        request.app.state.chat_requests.increment()
        target_kb, pipeline, service = _get_chat_for_request(request, kb, body.session_id, model_id=body.model_id)
        sources = _check_sources(pipeline, body.sources)
        session_id = body.session_id or uuid.uuid4().hex
        request.state.log_extra = f" kb={target_kb.id} session={session_id}" + _sources_log(sources)

        def events():
            start = time.perf_counter()
            try:
                for event, data in service.stream(session_id, body.message, sources):
                    if event == "citations":
                        data = {"citations": [to_citation(n, doc).model_dump() for n, doc in data["citations"]]}
                    elif event == "done":
                        data = {**data, "took_ms": round((time.perf_counter() - start) * 1000, 1)}
                    yield _sse(event, data)
            except GenerationError as exc:
                logger.exception("对话模型调用失败")
                error = _generation_http_error(exc)
                yield _sse("error", {"error": ERROR_CODES[error.status_code], "detail": error.detail})
            except Exception:
                logger.exception("对话流处理失败")
                yield _sse("error", {"error": "internal_error", "detail": INTERNAL_ERROR_MESSAGE})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get(
        "/chat/sessions",
        response_model=SessionListResponse,
        response_model_exclude_none=True,
        responses=error_models,
    )
    def list_chat_sessions(
        request: Request,
        kb: str | None = Query(None, description="可选，知识库 ID"),
        scope: str = Query("kb", pattern="^(kb|all)$", description="kb：仅当前知识库（默认）；all：跨全部知识库并返回 kb_id"),
    ):
        """会话列表（按最近使用倒序）。直接读库，对话 Agent 未就绪时同样可用。"""
        if scope == "all":
            sessions = request.app.state.chat_store.list_sessions(kb_id=None)
            return SessionListResponse(
                sessions=[{**item, "updated_at": _iso(item["updated_at"])} for item in sessions]
            )
        target_kb = _resolve_kb(request, kb)
        sessions = request.app.state.chat_store.list_sessions(kb_id=target_kb.id)
        if (
            not sessions
            and target_kb.id == DEFAULT_KB_ID
            and request.app.state.chat is not None
            and request.app.state.chat.store is not request.app.state.chat_store
        ):
            sessions = request.app.state.chat.list_sessions()
        return SessionListResponse(
            sessions=[
                {
                    "session_id": item["session_id"],
                    "title": item["title"],
                    "updated_at": _iso(item["updated_at"]),
                    "message_count": item["message_count"],
                }
                for item in sessions
            ]
        )

    @app.get("/chat/sessions/{session_id}", response_model=SessionResponse, responses=error_models)
    def get_chat_session(request: Request, session_id: str = PathParam(pattern=SESSION_ID_PATTERN)):
        """会话的全部消息历史。会话不存在或已删除返回 404。对话 Agent 未就绪时直接读库。"""
        kb_id = request.app.state.chat_store.get_kb_id(session_id)
        service = None
        if kb_id is not None:
            kb_obj = request.app.state.kb_store.get(kb_id)
            if kb_obj is not None and request.app.state.registry.get_cached_pipeline(kb_obj.id) is not None:
                service = request.app.state.registry.get_chat(kb_obj)
        elif request.app.state.chat is not None:
            service = request.app.state.chat
        else:
            raise HTTPException(status_code=404, detail=f"没有这个会话：{session_id}")
        if service is not None:
            messages = service.history(session_id)
        else:
            messages = read_session_history(request.app.state.db, request.app.state.chat_store, session_id)
        if messages is None:
            raise HTTPException(status_code=404, detail=f"没有这个会话：{session_id}")
        messages = [
            {**m, "citations": [to_citation(n, doc) for n, doc in m["citations"]]} if "citations" in m else m
            for m in messages
        ]
        return SessionResponse(session_id=session_id, messages=messages)

    @app.delete("/chat/sessions/{session_id}", response_model=SessionDeleteResponse, responses=error_models)
    def delete_chat_session(request: Request, session_id: str = PathParam(pattern=SESSION_ID_PATTERN)):
        """删除会话（消息历史、引用、会话记录一并删除）。对话 Agent 未就绪时同样可用。"""
        kb_id = request.app.state.chat_store.get_kb_id(session_id)
        service = None
        if kb_id is not None:
            kb_obj = request.app.state.kb_store.get(kb_id)
            if kb_obj is not None and request.app.state.registry.get_cached_pipeline(kb_obj.id) is not None:
                service = request.app.state.registry.get_chat(kb_obj)
        elif request.app.state.chat is not None:
            service = request.app.state.chat
        else:
            raise HTTPException(status_code=404, detail=f"没有这个会话：{session_id}")
        if service is not None:
            deleted = service.delete(session_id)
        else:
            deleted = delete_session_offline(request.app.state.db, request.app.state.chat_store, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"没有这个会话：{session_id}")
        return SessionDeleteResponse(session_id=session_id, deleted=True)

    def _ingest_runner(pipeline: RAGPipeline, kb: KnowledgeBase, kb_cfg: Settings):
        """后台任务体：入库 -> 有变化则重建 BM25 快照（原子替换）-> 有文件失败则整体标记 failed。"""
        accepts_chunk_params = "chunk_size" in inspect.signature(ingest_fn).parameters

        def run(job):
            handler = progress_handler(job)

            def on_progress(event, **info):
                handler(event, **info)
                if event == "file_failed":
                    job.update(skipped_files=[*job.skipped_files, f"{info['name']}（入库失败）"])

            result, failure = None, None
            try:
                if accepts_chunk_params:
                    result = ingest_fn(
                        pipeline,
                        kb_cfg,
                        on_progress,
                        chunk_size=kb.chunk_size,
                        chunk_overlap=kb.chunk_overlap,
                    )
                else:
                    result = ingest_fn(pipeline, kb_cfg, on_progress)
            except Exception as exc:
                logger.exception("入库中断（kb=%s）", kb.id)
                failure = exc
            if result is None or result.changed:
                job.update(current_file="重建 BM25 索引")
                try:
                    pipeline.retriever.refresh()
                except Exception as exc:
                    logger.exception("BM25 索引刷新失败（kb=%s）", kb.id)
                    failure = failure or RuntimeError(f"入库已完成，但 BM25 索引刷新失败：{exc}")
            if failure is not None:
                raise failure
            if result.failed_files:
                details = "; ".join(f"{name}: {reason}" for name, reason in result.failed_files.items())
                raise RuntimeError(f"{len(result.failed_files)} 个文件入库失败（其余文件已入库）：{details}")

        return run

    def _start_job(request: Request, kb: KnowledgeBase, pipeline: RAGPipeline, kb_cfg: Settings, conflict_detail=None):
        try:
            return jobs.start(
                _ingest_runner(pipeline, kb, kb_cfg),
                kb_id=kb.id,
                busy=request.app.state.registry.busy_lock(kb.id),
            )
        except JobRunningError as exc:
            raise HTTPException(status_code=409, detail=conflict_detail(exc) if conflict_detail else str(exc)) from exc

    def _get_ingest_pipeline(request: Request, kb: KnowledgeBase) -> tuple[RAGPipeline, Settings]:
        kb_cfg = request.app.state.registry.settings_for(kb)
        # 非默认新建库允许在空库时懒加载流水线并上传首份文档；默认库在无索引且使用自定义工厂时保持 503 语义
        allow_empty = (kb.id != DEFAULT_KB_ID) or (custom_pipeline_factory is None)
        pipeline = _kb_pipeline(request, kb, allow_empty=allow_empty)
        return pipeline, kb_cfg

    @app.post("/ingest", status_code=202, response_model=JobResponse, responses=error_models)
    def start_ingest(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """对指定知识库的数据目录做一次增量入库；后台运行，用 GET /ingest/jobs/{job_id} 查进度。"""
        target_kb = _resolve_kb(request, kb)
        pipeline, kb_cfg = _get_ingest_pipeline(request, target_kb)
        return JobResponse(**_start_job(request, target_kb, pipeline, kb_cfg).to_dict())

    @app.get("/ingest/jobs/{job_id}", response_model=JobResponse, responses=error_models)
    def get_ingest_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"没有这个入库任务：{job_id}")
        return JobResponse(**job.to_dict())

    @app.get("/documents", response_model=DocumentsResponse, responses=error_models)
    def list_indexed_documents(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """已入库的文档（按文件名汇总）。"""
        target_kb = _resolve_kb(request, kb)
        if target_kb.id != DEFAULT_KB_ID and request.app.state.registry.chunk_count(target_kb) == 0:
            return DocumentsResponse(documents=[])
        pipeline = _kb_pipeline(request, target_kb)
        return DocumentsResponse(documents=[DocumentInfo(**entry) for entry in pipeline.retriever.catalog()])

    @app.get("/documents/{name}/chunks", response_model=DocumentChunksResponse, responses=error_models)
    def list_document_chunks(
        name: str,
        request: Request,
        kb: str | None = Query(None, description="可选，知识库 ID"),
        q: str | None = Query(None, max_length=200, description="可选，按正文或章节关键字筛选"),
        heading: str | None = Query(None, max_length=300, description="可选，按章节路径筛选"),
        page: int | None = Query(None, ge=1, description="可选，按页码筛选（1 起）"),
        offset: int = Query(0, ge=0, description="分页偏移量"),
        limit: int = Query(20, ge=1, le=100, description="每页条数（1~100）"),
    ):
        """按文档原始顺序分页浏览某份已入库文档的全部切片，用于排查解析与切分质量。"""
        target_kb = _resolve_kb(request, kb)
        pipeline = _kb_pipeline(request, target_kb)
        lister = getattr(pipeline.retriever, "list_document_chunks", None)
        if lister is None:
            raise HTTPException(status_code=501, detail="当前检索器不支持浏览文档片段")
        try:
            docs, total, filtered_total, toc = lister(
                name, q=q, heading=heading, page=page, offset=offset, limit=limit
            )
        except UnknownSourceError as exc:
            raise HTTPException(status_code=404, detail=f"索引中没有这个文档：{name}") from exc
        items = []
        for doc in docs:
            meta = doc.metadata or {}
            raw_page = meta.get("page")
            raw_idx = meta.get("chunk_index")
            items.append(
                DocumentChunkItem(
                    chunk_id=str(meta.get("chunk_id") or ""),
                    chunk_index=raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None,
                    text=doc.page_content,
                    length=len(doc.page_content),
                    page=raw_page + 1 if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None,
                    heading_path=meta.get("heading_path") or None,
                )
            )
        return DocumentChunksResponse(
            name=name,
            total=total,
            filtered_total=filtered_total,
            offset=offset,
            limit=limit,
            toc=toc,
            chunks=items,
        )

    @app.post("/documents", status_code=202, response_model=UploadResponse, responses=error_models)
    def upload_document(
        request: Request,
        file: UploadFile = File(...),
        kb: str | None = Query(None, description="可选，知识库 ID"),
    ):
        """上传一个文档到指定知识库的数据目录并立即开始增量入库（同名文件覆盖）。"""
        target_kb = _resolve_kb(request, kb)
        pipeline, kb_cfg = _get_ingest_pipeline(request, target_kb)
        name = sanitize_filename(file.filename)
        if name is None:
            raise HTTPException(status_code=400, detail="文件名无效：不能为空，不能以 . 或 ~$ 开头，不能是 README")
        extension = Path(name).suffix.lower()
        if extension in LEGACY_EXTS:
            raise HTTPException(status_code=400, detail=f"不支持旧版 {extension}：请先另存为 .docx 再上传")
        if extension not in SUPPORTED_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的格式 {extension or '（无扩展名）'}；支持：{'、'.join(sorted(SUPPORTED_EXTS))}",
            )
        kb_cfg.data_dir.mkdir(parents=True, exist_ok=True)
        temporary = _save_upload(file, kb_cfg.data_dir, max_upload_bytes, kb_cfg.max_upload_mb)
        try:
            os.replace(temporary, kb_cfg.data_dir / name)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        job = _start_job(
            request,
            target_kb,
            pipeline,
            kb_cfg,
            conflict_detail=lambda exc: f"文件 {name} 已保存，但当前有{exc.label}在运行：请等它结束后调用 POST /ingest",
        )
        return UploadResponse(filename=name, **job.to_dict())

    @app.delete("/documents/{name}", response_model=DeleteResponse, responses=error_models)
    def delete_indexed_document(name: str, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """删除文档：源文件、索引中的片段和元数据，并刷新 BM25。"""
        target_kb = _resolve_kb(request, kb)
        pipeline, kb_cfg = _get_ingest_pipeline(request, target_kb)
        if sanitize_filename(name) != name:
            raise HTTPException(status_code=404, detail=f"没有这个文档：{name}")
        retriever = pipeline.retriever
        indexed = any(entry["name"] == name for entry in retriever.catalog())
        if not indexed and not (kb_cfg.data_dir / name).is_file():
            raise HTTPException(status_code=404, detail=f"没有这个文档：{name}")
        try:
            with jobs.exclusive(busy=request.app.state.registry.busy_lock(target_kb.id)):
                count = delete_document(
                    name,
                    kb_cfg.data_dir,
                    retriever.store,
                    kb_cfg.meta_file,
                    lock=pipeline.lock,
                    sources=retriever.resolve_sources([name]) if indexed else None,
                )
                retriever.refresh()
        except JobRunningError as exc:
            raise HTTPException(status_code=409, detail=f"{exc}，请稍后再删除") from exc
        return DeleteResponse(name=name, chunks_deleted=count)

    # ------------------------------------------------------------------ 评测题集

    def _question_store(request: Request) -> QuestionStore:
        return request.app.state.question_store

    @app.get("/eval-questions", response_model=QuestionListResponse, responses=error_models)
    def list_eval_questions(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """评测题集（按 id 升序，按知识库过滤）。"""
        target_kb = _resolve_kb(request, kb)
        return QuestionListResponse(items=_question_store(request).list(kb_id=target_kb.id))

    @app.post("/eval-questions", status_code=201, response_model=QuestionResponse, responses=question_error_models)
    def create_eval_question(body: QuestionCreate, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """新增一道题，id 自动分配；字段校验失败 422（带 errors）。"""
        target_kb = _resolve_kb(request, kb)
        return _question_store(request).create(body.model_dump(exclude_unset=True), kb_id=target_kb.id)

    @app.post("/eval-questions/import", response_model=QuestionImportResponse, responses=question_error_models)
    def import_eval_questions(body: QuestionImportRequest, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """批量导入（按知识库隔离）。"""
        target_kb = _resolve_kb(request, kb)
        return _question_store(request).import_items(body.items, body.mode, kb_id=target_kb.id)

    @app.get("/eval-questions/export", response_model=list[dict], responses=error_models)
    def export_eval_questions(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """导出指定知识库的题集。"""
        target_kb = _resolve_kb(request, kb)
        return JSONResponse(
            _question_store(request).export(kb_id=target_kb.id),
            headers={"Content-Disposition": 'attachment; filename="eval_questions.json"'},
        )

    @app.put("/eval-questions/{question_id}", response_model=QuestionResponse, responses=question_error_models)
    def update_eval_question(question_id: int, body: QuestionUpdate, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """只改请求里出现的字段（传 null 清空可选字段）。"""
        kb_filter = _resolve_kb(request, kb).id if kb is not None else None
        updated = _question_store(request).update(question_id, body.model_dump(exclude_unset=True), kb_id=kb_filter)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"没有这道题：{question_id}")
        return updated

    @app.delete("/eval-questions/{question_id}", response_model=QuestionDeleteResponse, responses=error_models)
    def delete_eval_question(question_id: int, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        kb_filter = _resolve_kb(request, kb).id if kb is not None else None
        if not _question_store(request).delete(question_id, kb_id=kb_filter):
            raise HTTPException(status_code=404, detail=f"没有这道题：{question_id}")
        return QuestionDeleteResponse(deleted=True)

    # ------------------------------------------------------------------ 体检

    def _diagnose_runner(pipeline: RAGPipeline, kb: KnowledgeBase, kb_cfg: Settings, questions: list[dict], duplicates: int, mode: str):
        """后台任务体：用开始时的题目快照跑体检，报告存进数据库，返回报告 id。"""
        db = app.state.db
        chat_requests = app.state.chat_requests
        load_seconds = app.state.registry.model_load_seconds

        def run(job: DiagnoseJob) -> int:
            report = run_diagnosis(
                pipeline,
                kb_cfg,
                questions,
                mode,
                load_seconds,
                duplicates,
                on_progress=lambda done, total: job.update(done=done, total=total),
                chat_requests=lambda: chat_requests.value,
            )
            report["params"]["kb_id"] = kb.id
            report["params"]["chunk_size"] = kb.chunk_size
            report["params"]["chunk_overlap"] = kb.chunk_overlap
            return ReportStore(db).save(report, "web", kb_id=kb.id)

        return run

    @app.post("/diagnose", status_code=202, response_model=DiagnoseJobResponse, responses=error_models)
    def start_diagnose(request: Request, body: DiagnoseRequest | None = None, kb: str | None = Query(None, description="可选，知识库 ID")):
        """开始一次体检（后台运行，不调用大模型）；按知识库互斥，冲突 409。"""
        body = body or DiagnoseRequest()
        target_kb = _resolve_kb(request, kb)
        kb_cfg = request.app.state.registry.settings_for(target_kb)
        pipeline = _kb_pipeline(request, target_kb)
        if not request.app.state.registry.chunk_count(target_kb):
            raise HTTPException(status_code=503, detail=INDEX_MISSING_MESSAGE)
        mode = body.mode or kb_cfg.mode
        _check_mode(pipeline, mode, kb_cfg)
        questions = _question_store(request).list(kb_id=target_kb.id)
        if body.limit is not None:
            questions = questions[: body.limit]
        questions, duplicates = dedupe_questions(questions)
        if not questions:
            raise HTTPException(status_code=400, detail="评测题集是空的：请先在体检页添加题目，或导入题集")
        try:
            job = diagnose_jobs.start(
                _diagnose_runner(pipeline, target_kb, kb_cfg, questions, duplicates, mode),
                total=len(questions),
                kb_id=target_kb.id,
                busy=request.app.state.registry.busy_lock(target_kb.id),
            )
        except JobRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return DiagnoseJobResponse(**job.to_dict())

    @app.get("/diagnose/jobs/{job_id}", response_model=DiagnoseJobResponse, responses=error_models)
    def get_diagnose_job(job_id: str):
        job = diagnose_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"没有这个体检任务：{job_id}")
        return DiagnoseJobResponse(**job.to_dict())

    @app.get("/diagnose/reports", response_model=ReportListResponse, responses=error_models)
    def list_diagnose_reports(request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        """体检报告列表（按知识库过滤，新的在前）。"""
        target_kb = _resolve_kb(request, kb)
        return ReportListResponse(items=request.app.state.report_store.list(kb_id=target_kb.id))

    @app.get("/diagnose/reports/{report_id}", response_model=ReportResponse, responses=error_models)
    def get_diagnose_report(report_id: int, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        kb_filter = _resolve_kb(request, kb).id if kb is not None else None
        report = request.app.state.report_store.get(report_id, kb_id=kb_filter)
        if report is None:
            raise HTTPException(status_code=404, detail=f"没有这份报告：{report_id}")
        return report

    @app.delete("/diagnose/reports/{report_id}", response_model=ReportDeleteResponse, responses=error_models)
    def delete_diagnose_report(report_id: int, request: Request, kb: str | None = Query(None, description="可选，知识库 ID")):
        kb_filter = _resolve_kb(request, kb).id if kb is not None else None
        if not request.app.state.report_store.delete(report_id, kb_id=kb_filter):
            raise HTTPException(status_code=404, detail=f"没有这份报告：{report_id}")
        return ReportDeleteResponse(deleted=True)

    # ------------------------------------------------------------------ 系统配置与多对话模型

    def _record_to_llm_info(rec: LLMModelRecord) -> LLMModelInfo:
        return LLMModelInfo(
            id=rec.id,
            name=rec.name,
            source="db",
            protocol=rec.protocol,  # type: ignore[arg-type]
            base_url=rec.base_url,
            model=rec.model,
            has_api_key=bool(rec.api_key),
            api_key_hint=rec.api_key_hint,
            temperature=rec.temperature,
            max_tokens=rec.max_tokens,
            timeout=rec.timeout,
            is_default=rec.is_default,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )

    def _list_all_llm_models(request: Request) -> tuple[list[LLMModelInfo], str | None]:
        llm_store: LLMModelStore = request.app.state.llm_store
        db_records = llm_store.list()
        has_db_default = any(rec.is_default for rec in db_records)
        items: list[LLMModelInfo] = [_record_to_llm_info(rec) for rec in db_records]
        active_default_id: str | None = next((rec.id for rec in db_records if rec.is_default), None)

        env_cfg = settings.llm_config("answer")
        if env_cfg.configured:
            env_is_default = not has_db_default
            env_item = LLMModelInfo(
                id=ENV_MODEL_ID,
                name=f"环境默认 ({env_cfg.model})",
                source="env",
                protocol=env_cfg.protocol,
                base_url=env_cfg.base_url or "",
                model=env_cfg.model or "",
                has_api_key=env_cfg.api_key is not None,
                api_key_hint=mask_api_key(env_cfg.api_key.get_secret_value() if env_cfg.api_key else None),
                temperature=env_cfg.temperature,
                max_tokens=env_cfg.max_tokens,
                timeout=env_cfg.timeout,
                is_default=env_is_default,
            )
            if env_is_default:
                items.insert(0, env_item)
                active_default_id = ENV_MODEL_ID
            else:
                items.append(env_item)
        elif active_default_id is None and items:
            active_default_id = items[0].id
        return items, active_default_id

    @app.get("/system/config", response_model=SystemConfigResponse, responses=error_models)
    def get_system_config(request: Request):
        """系统级配置总览：多对话模型列表、Embedding/Reranker 模型状态、向量库与全局默认检索参数。"""
        items, active_default_id = _list_all_llm_models(request)
        default_pipe = request.app.state.registry.get_cached_pipeline(DEFAULT_KB_ID)
        device = default_pipe.device if (default_pipe is not None and default_pipe.device) else _device_text(settings)
        return SystemConfigResponse(
            llm_models=items,
            active_default_model_id=active_default_id,
            embedding=ModelInfo(provider=settings.embedding_provider, model=settings.embedding_model),
            reranker=ModelInfo(
                provider=settings.reranker_provider,
                model=None if settings.reranker_provider == "none" else settings.reranker_model,
            ),
            vector_store=settings.vector_store,
            device=device,
            retrieval_defaults=SystemRetrievalDefaults(
                mode=settings.mode,
                rerank_k=settings.rerank_k,
                min_score=settings.min_score,
                context_min_score=settings.context_min_score,
                chat_history_turns=settings.chat_history_turns,
                agent_max_tool_calls=settings.agent_max_tool_calls,
            ),
            auth_required=api_key is not None,
        )

    @app.get("/llm-models", response_model=LLMModelListResponse, responses=error_models)
    def list_llm_models(request: Request):
        """列出所有可用的对话模型（含环境变量默认项与系统配置页新增的模型，不含明文 API Key）。"""
        items, active_default_id = _list_all_llm_models(request)
        return LLMModelListResponse(items=items, active_default_id=active_default_id)

    @app.post("/llm-models", status_code=201, response_model=LLMModelInfo, responses=error_models)
    def create_llm_model(body: LLMModelCreate, request: Request):
        """新增一个 OpenAI 兼容对话模型配置。"""
        llm_store: LLMModelStore = request.app.state.llm_store
        try:
            rec = llm_store.create(
                name=body.name,
                protocol=body.protocol,
                base_url=body.base_url,
                api_key=body.api_key,
                model=body.model,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                timeout=body.timeout,
                is_default=body.is_default,
            )
        except LLMModelValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMModelConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if rec.is_default:
            request.app.state.registry.invalidate_llm(None)
        return _record_to_llm_info(rec)

    @app.patch("/llm-models/{model_id}", response_model=LLMModelInfo, responses=error_models)
    def update_llm_model(model_id: str, body: LLMModelUpdate, request: Request):
        """修改自定义对话模型配置；api_key 留空或不传时保留原密钥。"""
        llm_store: LLMModelStore = request.app.state.llm_store
        fields_set = body.model_fields_set
        try:
            rec = llm_store.update(
                model_id,
                name=body.name if "name" in fields_set else None,
                protocol=body.protocol if "protocol" in fields_set else None,
                base_url=body.base_url if "base_url" in fields_set else None,
                api_key=body.api_key if "api_key" in fields_set else None,
                model=body.model if "model" in fields_set else None,
                temperature=body.temperature if "temperature" in fields_set else None,
                max_tokens=body.max_tokens if "max_tokens" in fields_set else None,
                timeout=body.timeout if "timeout" in fields_set else None,
                clear_temperature=("temperature" in fields_set and body.temperature is None),
                clear_max_tokens=("max_tokens" in fields_set and body.max_tokens is None),
                clear_timeout=("timeout" in fields_set and body.timeout is None),
                is_default=body.is_default if "is_default" in fields_set else None,
            )
        except LLMModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMModelValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMModelConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        request.app.state.registry.invalidate_llm(None if rec.is_default else rec.id)
        return _record_to_llm_info(rec)

    @app.post("/llm-models/{model_id}/default", response_model=LLMModelListResponse, responses=error_models)
    def set_default_llm_model(model_id: str, request: Request):
        """将指定对话模型设为系统默认（传 'env' 恢复使用 .env 配置）。"""
        llm_store: LLMModelStore = request.app.state.llm_store
        if model_id == ENV_MODEL_ID and not settings.llm_configured:
            raise HTTPException(status_code=400, detail=".env 未配置默认大模型，无法设为默认")
        try:
            llm_store.set_default(model_id)
        except LLMModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        request.app.state.registry.invalidate_llm(None)
        items, active_default_id = _list_all_llm_models(request)
        return LLMModelListResponse(items=items, active_default_id=active_default_id)

    @app.delete("/llm-models/{model_id}", response_model=LLMModelDeleteResponse, responses=error_models)
    def delete_llm_model(model_id: str, request: Request):
        """删除自定义对话模型配置（环境变量默认项不可删除）。"""
        llm_store: LLMModelStore = request.app.state.llm_store
        try:
            deleted = llm_store.delete(model_id)
        except LLMModelValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"未找到对话模型：{model_id}")
        request.app.state.registry.invalidate_llm(model_id)
        return LLMModelDeleteResponse(id=model_id, deleted=True)

    @app.post("/llm-models/{model_id}/test", response_model=LLMModelTestResponse, responses=error_models)
    def test_llm_model(model_id: str, request: Request):
        """发送一次最小对话请求测试指定模型的连通性（不暴露 API Key）。"""
        try:
            _, llm_cfg = request.app.state.registry.resolve_llm_config(model_id)
        except LLMModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if llm_cfg is None or not llm_cfg.configured:
            raise HTTPException(status_code=400, detail="模型配置不完整")
        test_cfg = llm_cfg.__class__(
            protocol=llm_cfg.protocol,
            base_url=llm_cfg.base_url,
            api_key=llm_cfg.api_key,
            model=llm_cfg.model,
            temperature=llm_cfg.temperature,
            max_tokens=32,
            timeout=min(llm_cfg.timeout, 15.0),
            max_retries=0,
        )
        start = time.perf_counter()
        try:
            chat_model = create_chat_model_from_config(test_cfg)
            if chat_model is None:
                return LLMModelTestResponse(ok=False, latency_ms=0.0, error="模型配置不完整")
            msg = chat_model.invoke("请只回复 OK")
            reply = (getattr(msg, "text", None) or getattr(msg, "content", "") or "").strip()
            return LLMModelTestResponse(
                ok=True,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                reply=reply[:120] or "OK",
            )
        except Exception as exc:
            latency = round((time.perf_counter() - start) * 1000, 1)
            err_msg = f"{type(exc).__name__}: {str(exc)[:200]}"
            if llm_cfg.api_key is not None:
                secret = llm_cfg.api_key.get_secret_value()
                if secret:
                    err_msg = err_msg.replace(secret, "***")
            return LLMModelTestResponse(
                ok=False,
                latency_ms=latency,
                error=err_msg,
            )

    @app.get("/chunks/{chunk_id}/neighbors", response_model=NeighborsResponse, responses=error_models)
    def get_chunk_neighbors(
        chunk_id: str,
        request: Request,
        kb: str | None = Query(None, description="可选，知识库 ID"),
        before: int = Query(1, ge=0, le=5, description="向前读取的相邻片段数（0~5）"),
        after: int = Query(1, ge=0, le=5, description="向后读取的相邻片段数（0~5）"),
    ):
        """按文档顺序返回指定片段及其前后相邻片段（用于展开被切分截断的上下文）。"""
        target_kb = _resolve_kb(request, kb)
        pipeline = _kb_pipeline(request, target_kb)
        get_neighbors = getattr(pipeline.retriever, "get_neighbor_chunks", None)
        if get_neighbors is None:
            raise HTTPException(status_code=501, detail="当前检索器不支持读取邻接片段")
        try:
            docs = get_neighbors(chunk_id, before=before, after=after)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"未找到片段：{chunk_id}") from exc
        chunks = [to_neighbor_chunk(doc) for doc in docs]
        source = chunks[0].source if chunks else "?"
        return NeighborsResponse(target_chunk_id=chunk_id, source=source, chunks=chunks)

    mcp_server = MCPServer(
        lambda: app.state.pipeline,
        settings,
        get_registry=lambda: app.state.registry,
        get_kb_store=lambda: app.state.kb_store,
    )

    @app.post("/mcp", include_in_schema=True)
    async def mcp_endpoint(request: Request):
        """MCP Streamable HTTP（JSON-RPC 2.0）端点：暴露 search_knowledge、get_neighbor_chunks、list_documents、文档目录资源与提示词模板。"""
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": PARSE_ERROR, "message": "无效的 JSON 请求体"}},
            )
        result = await asyncio.to_thread(mcp_server.handle_payload, payload)
        if result is None:
            return Response(status_code=202)
        return JSONResponse(status_code=200, content=result)

    @app.get("/mcp", include_in_schema=False)
    def mcp_get_not_allowed():
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.delete("/mcp", include_in_schema=False)
    def mcp_delete_session():
        return Response(status_code=204)

    _mount_web(app, settings.web_dist)
    return app


def _mount_web(app: FastAPI, dist: Path) -> None:
    """托管前端构建产物。放在所有 API 路由之后注册，且只匹配前端自己的路径（/assets/*、/、/library、/diagnose、/c/{id}），
    所以不会遮住 GET /documents、/health 这类 JSON 接口。dist 是否存在在请求时才检查：服务运行中重新 pnpm build 也立即生效。"""
    index = dist / "index.html"

    def page():
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})  # 入口页不缓存，哈希资源可长缓存
        return HTMLResponse(f"<!doctype html><meta charset=utf-8><title>RAG 知识库</title><p>{WEB_MISSING_HINT}</p>")

    for route in (
        "/",
        "/kbs",
        "/settings",
        "/library",
        "/diagnose",
        "/c/{session_id}",
        "/kb/{kb_id}",
        "/kb/{kb_id}/library",
        "/kb/{kb_id}/search",
        "/kb/{kb_id}/diagnose",
        "/kb/{kb_id}/settings",
        "/kb/{kb_id}/c/{session_id}",
    ):  # GET /diagnose 是页面；同路径的 POST /diagnose 是 API
        app.add_api_route(route, page, methods=["GET"], include_in_schema=False)

    def asset(path: str):
        root = (dist / "assets").resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root) or not target.is_file():  # 目录穿越 / 不存在 -> 404（不回退 index.html）
            raise HTTPException(status_code=404, detail="资源不存在")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable"})  # 文件名带内容哈希

    app.add_api_route("/assets/{path:path}", asset, methods=["GET"], include_in_schema=False)


app = create_app()


def serve(host: str | None = None, port: int | None = None) -> None:
    """用 uvicorn 在当前进程里启动服务（ragbase serve）；host / port 缺省取配置（RAG_HOST / RAG_PORT）。"""
    runtime = get_settings()
    host = host or runtime.host
    if runtime.api_key is None and not is_loopback_host(host):
        logger.warning(NO_AUTH_EXPOSED_WARNING)
    uvicorn.run(
        app,
        host=host,
        port=port or runtime.port,
        log_level=runtime.log_level.lower(),
        access_log=False,  # 访问日志由上面的中间件统一输出（带请求 ID），避免重复
    )
