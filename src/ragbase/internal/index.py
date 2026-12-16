"""不可变的库级索引代。支持引用计数并发读取、按需跳过 BM25、以及 pgvector 服务端零回传复制。"""
import contextvars
import json
import shutil
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched
from uuid import uuid4

from ragbase.types import Document

from ragbase.index_info import current_signature
from ragbase.ingest.cleaner import clean_documents
from ragbase.ingest.common import embedding_input, prepare_file_chunks
from ragbase.ingest.splitter import split_documents
from ragbase.models.factory import create_embeddings, create_reranker
from ragbase.retrieval.hybrid import HybridRetriever
from ragbase.vectorstores import create_vector_store

_PARSE = threading.Lock()


class UnusableIndex(Exception):
    """旧索引无法校验或读取，不能复制其中的向量。"""


class ParseFailed(Exception):
    pass


@dataclass
class _CachedReader:
    reader: HybridRetriever
    has_bm25: bool
    refs: int = 0
    evicted: bool = False


def preview(text, params):
    docs, _ = clean_documents([Document(page_content=text, metadata={"source": "preview.md"})])
    parts, _ = split_documents(docs, **params)
    return dict(total=len(parts), truncated=len(parts) > 20,
                items=[dict(chunk_index=i, content=d.page_content) for i, d in enumerate(parts[:20])])


def citation(d):
    m = d.metadata
    return dict(kb_id=m["kb_id"], doc_id=m["source"], doc_name=m["doc_name"], revision=m["revision"],
                chunk_id=m["chunk_id"], content=d.page_content, heading_path=m.get("heading_path"),
                page=m["page"] + 1 if "page" in m else None)


class Index:
    def __init__(self, settings, root):
        self.settings = settings
        self.root = root
        self.embeddings = create_embeddings(settings)
        # 复用同一个精排 HTTP 连接池，关闭跨请求内存缓存以保证线程安全与精确用量统计。
        self.reranker = create_reranker(settings)
        if hasattr(self.reranker, "_cache_enabled"):
            self.reranker._cache_enabled = False
        self.cache: OrderedDict[tuple[str, str], _CachedReader] = OrderedDict()
        # 仅保护缓存字典、引用计数和指针切换；向量查询、BM25 召回与模型请求均在锁外并发执行。
        self.lock = threading.RLock()

    def close(self):
        with self.lock:
            for entry in self.cache.values():
                if entry.refs == 0:
                    entry.reader.store.close()
                else:
                    entry.evicted = True
            self.cache.clear()
        self.embeddings._client.close()
        rerank_client = getattr(self.reranker, "_client", None)
        if rerank_client is not None:
            rerank_client.close()

    def _evict_entry(self, entry: _CachedReader) -> None:
        """在 self.lock 内调用：无在途读者时立即关闭，否则标记等待最后一位读者退出后关闭。"""
        if entry.refs == 0:
            entry.reader.store.close()
        else:
            entry.evicted = True

    def store(self, physical, gen):
        if self.settings.vector_store == "pgvector":
            return create_vector_store(self.settings.model_copy(update={
                "collection": f"{physical}:{gen}"}))
        directory = self.root / physical / gen
        return create_vector_store(self.settings.model_copy(update={
            "collection": physical, "db_dir": directory / "vectors"}))

    def snapshot(self, physical, gen, store, count, *, need_bm25: bool = True):
        reader = HybridRetriever(
            store,
            None,
            mode="hybrid" if need_bm25 else "vector",
            build_bm25=need_bm25,
            cache_dir=self.root / physical / gen / "bm25",
            final_k=self.settings.retrieve_k,
            per_route_k=self.settings.per_route_k,
        )
        if store.count() != count:
            raise RuntimeError("索引不完整")
        if need_bm25 and reader.bm25_chunk_count != count:
            raise RuntimeError("索引不完整")
        return reader

    def checked(self, library, count):
        physical, gen = library["physical"], library["generation"]
        path = self.root / physical / gen / "signature.json"
        if json.loads(path.read_text()) != current_signature(self.settings).to_dict():
            raise RuntimeError("向量模型已更改")
        store = self.store(physical, gen)
        try:
            if store.count() != count:
                raise RuntimeError("索引不完整")
            return store
        except Exception:
            store.close()
            raise

    def _get_or_load_entry(self, library, count, *, need_bm25: bool = True) -> _CachedReader:
        """必须在 self.lock 内调用。"""
        physical, gen = library["physical"], library["generation"]
        key = (physical, gen)
        existing = self.cache.get(key)
        if existing is not None and need_bm25 and not existing.has_bm25:
            # 之前以纯 vector 模式缓存，现在切换到 hybrid/bm25，按需升级构建 BM25。
            self._evict_entry(self.cache.pop(key))
            existing = None
        if existing is None:
            store = self.checked(library, count)
            try:
                reader = self.snapshot(physical, gen, store, count, need_bm25=need_bm25)
            except Exception:
                store.close()
                raise
            existing = _CachedReader(reader=reader, has_bm25=need_bm25)
            self.cache[key] = existing
            while len(self.cache) > self.settings.internal_cache:
                _, oldest = self.cache.popitem(last=False)
                self._evict_entry(oldest)
        self.cache.move_to_end(key)
        if existing.reader.store.count() != count:
            raise RuntimeError("索引不完整")
        return existing

    @contextmanager
    def acquire(self, library, count, *, need_bm25: bool = True):
        """锁内借出只读快照并增加引用计数，锁外并发执行查询，退出时释放引用。"""
        with self.lock:
            entry = self._get_or_load_entry(library, count, need_bm25=need_bm25)
            entry.refs += 1
        try:
            yield entry.reader
        finally:
            with self.lock:
                entry.refs -= 1
                if entry.evicted and entry.refs == 0:
                    entry.reader.store.close()

    def reader(self, library, count, *, need_bm25: bool = True):
        """仅在 lock 内使用（保留用于兼容直接调用方）。"""
        return self._get_or_load_entry(library, count, need_bm25=need_bm25).reader

    def purge(self, physical, keep, sources):
        directory = self.root / physical
        with self.lock:
            for key in list(self.cache):
                if key[0] == physical and key[1] != keep:
                    self._evict_entry(self.cache.pop(key))
        if self.settings.vector_store == "pgvector":
            from ragbase.vectorstores.pgvector import PgVectorStore

            url = self.settings.effective_pgvector_url()
            if url:
                PgVectorStore.purge_prefix(
                    url,
                    prefix=f"{physical}:",
                    keep=f"{physical}:{keep}" if keep else None,
                    schema=self.settings.effective_pgvector_schema(),
                )
        if directory.exists():
            for path in directory.iterdir():
                if path.name != keep and path.name not in sources:
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            if not sources and not keep:
                directory.rmdir()

    def add(self, store, library, job, params):
        try:
            with _PARSE:
                texts, metas, _, _ = prepare_file_chunks(
                    self.root / library["physical"] / job["filename"], **params)
            if not texts:
                raise ParseFailed()
        except Exception as exc:
            raise ParseFailed() from exc
        batches = [list(b) for b in batched(zip(texts, metas), 64)]
        if len(batches) == 1:
            batch_vectors = [self.embeddings.embed_documents([embedding_input(t, m) for t, m in batches[0]])]
        else:
            def _embed_one(batch):
                return self.embeddings.embed_documents([embedding_input(t, m) for t, m in batch])
            with ThreadPoolExecutor(max_workers=min(len(batches), 3), thread_name_prefix="ragbase-embed") as pool:
                futures = [pool.submit(contextvars.copy_context().run, _embed_one, b) for b in batches]
                batch_vectors = [f.result() for f in futures]
        for batch, vectors in zip(batches, batch_vectors):
            metadata = [dict(source=job["doc_id"], fid=job["doc_id"], revision=job["revision"],
                             doc_name=job["doc_name"], kb_id=library["kb"], physical=library["physical"],
                             **{k: m[k] for k in ("chunk_index", "page", "heading_path") if k in m})
                        for _, m in batch]
            store.upsert(["chunk_" + uuid4().hex for _ in batch], vectors, [t for t, _ in batch], metadata)
        return len(texts)

    def _old_batches(self, library, count):
        """只将旧代的读取异常标为不可复用，新代写入失败交由调用方处理。"""
        try:
            with self.lock:
                old = self.checked(library, count)
            try:
                yield from batched(old.iter_all(with_vectors=True), 256)
            finally:
                with self.lock:
                    old.close()
        except Exception as exc:
            raise UnusableIndex() from exc

    def _copy_old_generation(self, store, library, active, skip):
        old_total = sum(j["chunk_count"] for j in active)
        if self.settings.vector_store == "pgvector" and hasattr(store, "copy_from"):
            try:
                with self.lock:
                    self.checked(library, old_total).close()
            except Exception as exc:
                raise UnusableIndex() from exc
            store.copy_from(f"{library['physical']}:{library['generation']}", exclude_source=skip)
            return
        for batch in self._old_batches(library, old_total):
            rows = [r for r in batch if r.metadata["source"] != skip]
            if rows:
                store.upsert([r.id for r in rows], [r.vector for r in rows],
                             [r.text for r in rows], [r.metadata for r in rows])

    def build(self, library, active, params, *, ingest=None, remove=None):
        physical = library["physical"]
        gen = "gen_" + uuid4().hex
        directory = self.root / physical / gen
        directory.mkdir(parents=True)
        store = self.store(physical, gen)
        mode = json.loads(library["config"]).get("retrieval_mode", "hybrid")
        need_bm25 = mode != "vector"
        counts = {}
        try:
            if ingest is not None or remove is not None:
                skip = remove or ingest["doc_id"]
                counts = {j["job_id"]: j["chunk_count"] for j in active if j["doc_id"] != skip}
                if counts:
                    self._copy_old_generation(store, library, active, skip)
                active = [ingest] if ingest else []
            for job in active:
                counts[job["job_id"]] = self.add(store, library, job, params)
            if counts:
                self.snapshot(physical, gen, store, sum(counts.values()), need_bm25=need_bm25)
                (directory / "signature.json").write_text(json.dumps(current_signature(self.settings).to_dict()))
            return gen if counts else None, counts
        finally:
            store.close()
