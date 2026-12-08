"""多知识库运行时注册表：共享 Models + 按库懒加载 RAGPipeline / ChatService + 每库独立 BusyLock。"""
import inspect
import logging
import shutil
import threading
import time
from collections.abc import Callable

from langgraph.checkpoint.sqlite import SqliteSaver

from ragbase.agent.service import ChatService, build_chat_service
from ragbase.config import LLMConfig, Settings
from ragbase.db import Database
from ragbase.ingest.common import collection_count
from ragbase.ingest.jobs import BusyLock
from ragbase.kbs.layout import kb_dir, kb_settings
from ragbase.kbs.store import KBConflictError, KBStore, KnowledgeBase
from ragbase.llm.factory import create_chat_model_from_config
from ragbase.llm.store import ENV_MODEL_ID, LLMModelNotFoundError, LLMModelStore
from ragbase.retrieval.pipeline import Models, RAGPipeline, build_kb_pipeline, build_models
from ragbase.vectorstores import create_vector_store

logger = logging.getLogger(__name__)


def _invoke_chat_factory(
    factory,
    pipeline: RAGPipeline,
    settings: Settings,
    db: Database,
    kb: KnowledgeBase,
    model_id: str | None = None,
):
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
    if "model_id" in params:
        kwargs["model_id"] = model_id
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
        llm_store: LLMModelStore | None = None,
        pipeline_factory: Callable | None = None,
        chat_factory: Callable | None = None,
        count_fn: Callable[[Settings], int | None] | None = None,
    ):
        self.settings = settings
        self.db = db
        self.kb_store = kb_store
        self.llm_store = llm_store
        self._custom_pipeline_factory = pipeline_factory
        self._custom_chat_factory = chat_factory
        self._count_fn = count_fn or collection_count

        self._guard = threading.RLock()
        self._models: Models | None = None
        self._models_load_seconds: float = 0.0
        self._pipelines: dict[str, RAGPipeline] = {}
        self._chats: dict[tuple[str, str], ChatService | None] = {}
        self._llm_instances: dict[str, object] = {}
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

    def resolve_llm_config(self, model_id: str | None = None) -> tuple[str, LLMConfig | None]:
        """解析目标对话模型配置，返回 (model_key, LLMConfig | None)；显式指定不存在的 model_id 时抛 LLMModelNotFoundError。"""
        if model_id is not None and model_id.strip():
            clean = model_id.strip()
            if clean == ENV_MODEL_ID:
                cfg = self.settings.llm_config("answer")
                if not cfg.configured:
                    raise LLMModelNotFoundError(ENV_MODEL_ID)
                return ENV_MODEL_ID, cfg
            if self.llm_store is None:
                raise LLMModelNotFoundError(clean)
            record = self.llm_store.require(clean)
            return record.id, record.to_llm_config(self.settings)

        # 未显式指定：优先库内默认模型 → 其次 .env → 若 .env 也未配则回退库内首个模型
        if self.llm_store is not None:
            default_rec = self.llm_store.get_default()
            if default_rec is not None:
                return default_rec.id, default_rec.to_llm_config(self.settings)
        env_cfg = self.settings.llm_config("answer")
        if env_cfg.configured:
            return ENV_MODEL_ID, env_cfg
        if self.llm_store is not None:
            all_recs = self.llm_store.list()
            if all_recs:
                return all_recs[0].id, all_recs[0].to_llm_config(self.settings)
        return ENV_MODEL_ID, None

    def get_chat(self, kb: KnowledgeBase, *, model_id: str | None = None) -> ChatService | None:
        """获取指定知识库与对话模型的 ChatService（懒加载并缓存）；索引为空或大模型未配置返回 None。"""
        with self._guard:
            if self._custom_chat_factory is not None:
                if model_id and model_id.strip() and model_id.strip() != ENV_MODEL_ID and self.llm_store is not None:
                    self.llm_store.require(model_id.strip())
                resolved_key = (model_id or "").strip() or (
                    self.llm_store.get_default().id
                    if (self.llm_store is not None and self.llm_store.get_default() is not None)
                    else ENV_MODEL_ID
                )
                cache_key = (kb.id, resolved_key)
                if cache_key in self._chats:
                    return self._chats[cache_key]
                pipe = self.get_pipeline(kb, allow_empty=False)
                if pipe is None:
                    return None
                kb_cfg = self.settings_for(kb)
                service = _invoke_chat_factory(
                    self._custom_chat_factory, pipe, kb_cfg, self.db, kb, model_id=resolved_key
                )
                self._chats[cache_key] = service
                return service

            resolved_key, llm_cfg = self.resolve_llm_config(model_id)
            cache_key = (kb.id, resolved_key)
            if cache_key in self._chats:
                return self._chats[cache_key]
            pipe = self.get_pipeline(kb, allow_empty=False)
            if pipe is None or llm_cfg is None:
                return None
            kb_cfg = self.settings_for(kb)
            if resolved_key == ENV_MODEL_ID and self._models is not None and self._models.llm is not None:
                chat_model = self._models.llm
            else:
                chat_model = self._llm_instances.get(resolved_key)
                if chat_model is None:
                    chat_model = create_chat_model_from_config(llm_cfg)
                    if chat_model is None:
                        return None
                    self._llm_instances[resolved_key] = chat_model
            service = build_chat_service(
                pipe,
                kb_cfg,
                model=chat_model,
                db=self.db,
                kb_id=kb.id,
                kb_name=kb.name,
                kb_description=kb.description,
                kb_system_prompt=kb.system_prompt,
                kb_retrieval_mode=kb.retrieval_mode,
            )
            self._chats[cache_key] = service
            return service

    def invalidate_chat(self, kb_id: str) -> None:
        """知识库名称/描述/检索参数/提示词变更后重建该库全部模型的 ChatService。"""
        with self._guard:
            keys = [key for key in self._chats if key[0] == kb_id]
            chats = [self._chats.pop(key) for key in keys]
        for chat in chats:
            if chat is not None:
                try:
                    chat.close()
                except Exception:
                    logger.exception("关闭旧对话服务失败（kb=%s）", kb_id)

    def invalidate_llm(self, model_id: str | None = None) -> None:
        """对话模型变更 / 删除后清理对应模型与 ChatService 缓存；model_id 为 None 时清理全部。"""
        with self._guard:
            if model_id is None:
                chats = list(self._chats.values())
                self._chats.clear()
                self._llm_instances.clear()
            else:
                self._llm_instances.pop(model_id, None)
                keys = [key for key in self._chats if key[1] == model_id]
                chats = [self._chats.pop(key) for key in keys]
        for chat in chats:
            if chat is not None:
                try:
                    chat.close()
                except Exception:
                    logger.exception("关闭旧对话服务失败（model=%s）", model_id)

    def evict(self, kb_id: str) -> None:
        """关闭并移除指定知识库的缓存流水线与对话服务。"""
        with self._guard:
            keys = [key for key in self._chats if key[0] == kb_id]
            chats = [self._chats.pop(key) for key in keys]
            pipe = self._pipelines.pop(kb_id, None)
        for chat in chats:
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
            kb_ids = list(set(self._pipelines) | {key[0] for key in self._chats})
            self._llm_instances.clear()
        for kb_id in kb_ids:
            self.evict(kb_id)
