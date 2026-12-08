"""多知识库运行时注册表：共享 Models + 按库懒加载 RAGPipeline / ChatService + 每库独立 BusyLock。"""
import inspect
import logging
import shutil
import threading
import time
from collections.abc import Callable

from langgraph.checkpoint.sqlite import SqliteSaver

from ragbase.agent.service import ChatService, build_chat_service
from ragbase.config import Settings
from ragbase.db import Database
from ragbase.ingest.common import collection_count
from ragbase.ingest.jobs import BusyLock
from ragbase.kbs.layout import kb_dir, kb_settings
from ragbase.kbs.store import KBConflictError, KBStore, KnowledgeBase
from ragbase.retrieval.pipeline import Models, RAGPipeline, build_kb_pipeline, build_models
from ragbase.vectorstores import create_vector_store

logger = logging.getLogger(__name__)


def _invoke_chat_factory(factory, pipeline: RAGPipeline, settings: Settings, db: Database, kb: KnowledgeBase):
    params = inspect.signature(factory).parameters
    kwargs = {}
    if "db" in params:
        kwargs["db"] = db
    if "kb_id" in params:
        kwargs["kb_id"] = kb.id
    if "kb_name" in params:
        kwargs["kb_name"] = kb.name
    if "kb_description" in params:
        kwargs["kb_description"] = kb.description
    if "kb_system_prompt" in params:
        kwargs["kb_system_prompt"] = kb.system_prompt
    if "kb_retrieval_mode" in params:
        kwargs["kb_retrieval_mode"] = kb.retrieval_mode
    return factory(pipeline, settings, **kwargs)


class KBRegistry:
    """进程级多知识库运行时容器。

    - 全进程只加载一次 Models（本地 embedding / reranker / LLM + 共享推理锁）。
    - 每个知识库各自维护独立的 RAGPipeline、ChatService 与 BusyLock（按库串行、跨库并行）。
    - 支持测试注入自定义 pipeline_factory / chat_factory。
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        kb_store: KBStore,
        *,
        pipeline_factory: Callable | None = None,
        chat_factory: Callable | None = None,
        count_fn: Callable[[Settings], int | None] | None = None,
    ):
        self.settings = settings
        self.db = db
        self.kb_store = kb_store
        self._custom_pipeline_factory = pipeline_factory
        self._custom_chat_factory = chat_factory
        self._count_fn = count_fn or collection_count

        self._guard = threading.RLock()
        self._models: Models | None = None
        self._models_load_seconds: float = 0.0
        self._pipelines: dict[str, RAGPipeline] = {}
        self._chats: dict[str, ChatService | None] = {}
        self._busy_locks: dict[str, BusyLock] = {}

    @property
    def models_loaded(self) -> bool:
        with self._guard:
            return self._models is not None or bool(self._pipelines)

    @property
    def model_load_seconds(self) -> float:
        with self._guard:
            return self._models_load_seconds

    def settings_for(self, kb: KnowledgeBase) -> Settings:
        return kb_settings(self.settings, kb)

    def busy_lock(self, kb_id: str) -> BusyLock:
        with self._guard:
            lock = self._busy_locks.get(kb_id)
            if lock is None:
                lock = BusyLock()
                self._busy_locks[kb_id] = lock
            return lock

    def _ensure_models(self) -> Models:
        with self._guard:
            if self._models is None:
                start = time.perf_counter()
                self._models = build_models(self.settings)
                self._models_load_seconds = time.perf_counter() - start
            return self._models

    def chunk_count(self, kb: KnowledgeBase) -> int | None:
        """返回知识库当前向量库片段数（已加载流水线时直接读 store，否则轻量探测）。"""
        with self._guard:
            pipe = self._pipelines.get(kb.id)
        if pipe is not None:
            store = getattr(getattr(pipe, "retriever", None), "store", None)
            if store is not None and hasattr(store, "count"):
                try:
                    return store.count()
                except Exception:
                    pass
        return self._count_fn(self.settings_for(kb))

    def get_pipeline(self, kb: KnowledgeBase, *, allow_empty: bool = False) -> RAGPipeline | None:
        """获取指定知识库的 RAGPipeline（懒加载并缓存）。

        allow_empty=False（默认）：索引为空时返回 None（不加载模型）。
        allow_empty=True：用于首次上传/入库/重建，即使当前为空也构建流水线。
        """
        with self._guard:
            cached = self._pipelines.get(kb.id)
            if cached is not None:
                return cached

            kb_cfg = self.settings_for(kb)
            if not allow_empty:
                count = self._count_fn(kb_cfg)
                if not count:
                    return None

            start = time.perf_counter()
            try:
                if self._custom_pipeline_factory is not None:
                    pipe = self._custom_pipeline_factory(kb_cfg)
                    if self._models_load_seconds == 0.0:
                        self._models_load_seconds = time.perf_counter() - start
                else:
                    models = self._ensure_models()
                    pipe = build_kb_pipeline(models, kb_cfg, build_bm25=True)
            except Exception as exc:
                self.kb_store.set_status(kb.id, "error", str(exc) or type(exc).__name__)
                raise

            self._pipelines[kb.id] = pipe
            return pipe

    def get_cached_pipeline(self, kb_id: str) -> RAGPipeline | None:
        with self._guard:
            return self._pipelines.get(kb_id)

    def get_chat(self, kb: KnowledgeBase) -> ChatService | None:
        """获取指定知识库的 ChatService（懒加载并缓存）；索引为空或大模型未配置返回 None。"""
        with self._guard:
            if kb.id in self._chats:
                return self._chats[kb.id]
            pipe = self.get_pipeline(kb, allow_empty=False)
            if pipe is None:
                return None
            kb_cfg = self.settings_for(kb)
            if self._custom_chat_factory is not None:
                service = _invoke_chat_factory(self._custom_chat_factory, pipe, kb_cfg, self.db, kb)
            else:
                model = self._models.llm if self._models is not None else None
                service = build_chat_service(
                    pipe,
                    kb_cfg,
                    model=model,
                    db=self.db,
                    kb_id=kb.id,
                    kb_name=kb.name,
                    kb_description=kb.description,
                    kb_system_prompt=kb.system_prompt,
                    kb_retrieval_mode=kb.retrieval_mode,
                )
            self._chats[kb.id] = service
            return service

    def invalidate_chat(self, kb_id: str) -> None:
        """知识库名称/描述/阈值变更后重建 ChatService（让新系统提示词生效）。"""
        with self._guard:
            chat = self._chats.pop(kb_id, None)
            if chat is not None:
                try:
                    chat.close()
                except Exception:
                    logger.exception("关闭旧对话服务失败（kb=%s）", kb_id)

    def evict(self, kb_id: str) -> None:
        """关闭并移除指定知识库的缓存流水线与对话服务。"""
        with self._guard:
            chat = self._chats.pop(kb_id, None)
            pipe = self._pipelines.pop(kb_id, None)
        if chat is not None:
            try:
                chat.close()
            except Exception:
                logger.exception("关闭对话服务失败（kb=%s）", kb_id)
        if pipe is not None:
            store = getattr(getattr(pipe, "retriever", None), "store", None)
            if store is not None and hasattr(store, "close"):
                try:
                    store.close()
                except Exception:
                    logger.exception("关闭向量库失败（kb=%s）", kb_id)

    def delete_kb(self, kb: KnowledgeBase) -> None:
        """按崩溃安全顺序删除知识库：抢忙锁 → 删 LangGraph threads → 删 DB 行 → evict → 删目录/集合。"""
        lock = self.busy_lock(kb.id)
        lock.acquire(None, "delete_kb")
        try:
            all_kbs = self.kb_store.list()
            if len(all_kbs) <= 1:
                raise KBConflictError("不能删除最后一个知识库")

            # 1. 先清理 LangGraph checkpointer 中的 thread（独立连接，必须在主事务外）
            session_ids = self.kb_store.session_ids(kb.id)
            if session_ids:
                saver = SqliteSaver(self.db.new_connection())
                try:
                    for sid in session_ids:
                        try:
                            saver.delete_thread(sid)
                        except Exception:
                            logger.exception("删除会话 checkpoint 失败：kb=%s session=%s", kb.id, sid)
                finally:
                    saver.conn.close()

            # 2. 单事务删除 DB 中的会话、引用、题集、报告和知识库行
            self.kb_store.delete_kb_and_data(kb.id)

            # 3. 关闭并移除内存缓存
            self.evict(kb.id)

            # 4. 删除磁盘目录；Qdrant 服务端模式额外删集合
            if self.settings.vector_store == "qdrant" and self.settings.qdrant_url:
                try:
                    store = create_vector_store(self.settings_for(kb))
                    store.reset()
                    store.close()
                except Exception:
                    logger.exception("删除 Qdrant 服务端集合失败（kb=%s）", kb.id)
            directory = kb_dir(self.settings, kb.id)
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=False)
        finally:
            lock.release()
            with self._guard:
                self._busy_locks.pop(kb.id, None)

    def warm_existing(self) -> None:
        """启动时为非空知识库预加载流水线与对话服务；单个库出错只标 error，不阻塞整个服务启动。"""
        self.kb_store.reset_stale_rebuilding()
        for kb in self.kb_store.list():
            kb_cfg = self.settings_for(kb)
            if kb_cfg.data_dir.is_dir():
                for leftover in kb_cfg.data_dir.glob(".upload-*.tmp"):
                    leftover.unlink(missing_ok=True)
            if kb.status == "error":
                continue
            try:
                pipe = self.get_pipeline(kb, allow_empty=False)
                if pipe is not None:
                    self.get_chat(kb)
            except Exception:
                logger.exception("知识库 %s 启动加载失败，已标记为 error", kb.id)

    def close(self) -> None:
        with self._guard:
            kb_ids = list(set(self._pipelines) | set(self._chats))
        for kb_id in kb_ids:
            self.evict(kb_id)
