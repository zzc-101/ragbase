"""不可变的库级索引代。读取旧代只复制未修改文档的向量。"""
import json
import shutil
import threading
from collections import OrderedDict
from itertools import batched
from uuid import uuid4

from langchain_core.documents import Document

from ragbase.index_info import current_signature
from ragbase.ingest.cleaner import clean_documents
from ragbase.ingest.common import embedding_input, prepare_file_chunks
from ragbase.ingest.splitter import split_documents
from ragbase.models.factory import create_embeddings
from ragbase.retrieval.hybrid import HybridRetriever
from ragbase.vectorstores import create_vector_store

_PARSE = threading.Lock()


class UnusableIndex(Exception):
    """旧索引无法校验或读取，不能复制其中的向量。"""


class ParseFailed(Exception):
    pass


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
        self.cache = OrderedDict()
        # 本地快照的读取、逐出和指针切换互斥。模型网络请求在锁外。
        self.lock = threading.RLock()

    def close(self):
        for reader in self.cache.values():
            reader.store.close()
        self.cache.clear()
        self.embeddings._client.close()

    def store(self, physical, gen):
        if self.settings.vector_store == "pgvector":
            return create_vector_store(self.settings.model_copy(update={
                "collection": f"{physical}:{gen}"}))
        directory = self.root / physical / gen
        return create_vector_store(self.settings.model_copy(update={
            "collection": physical, "db_dir": directory / "vectors"}))

    def snapshot(self, physical, gen, store, count):
        reader = HybridRetriever(store, None, cache_dir=self.root / physical / gen / "bm25",
                                 final_k=self.settings.retrieve_k, per_route_k=self.settings.per_route_k)
        if reader.bm25_chunk_count != count or store.count() != count:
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

    def reader(self, library, count):
        """仅在 lock 内使用，避免持有已逐出的客户端。"""
        physical, gen = library["physical"], library["generation"]
        key = physical, gen
        if key not in self.cache:
            store = self.checked(library, count)
            try:
                self.cache[key] = self.snapshot(physical, gen, store, count)
            except Exception:
                store.close()
                raise
            while len(self.cache) > self.settings.internal_cache:
                self.cache.popitem(last=False)[1].store.close()
        self.cache.move_to_end(key)
        reader = self.cache[key]
        if reader.store.count() != count:
            raise RuntimeError("索引不完整")
        return reader

    def purge(self, physical, keep, sources):
        directory = self.root / physical
        with self.lock:
            for key in list(self.cache):
                if key[0] == physical and key[1] != keep:
                    self.cache.pop(key).store.close()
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
        for batch in batched(zip(texts, metas), 64):
            vectors = self.embeddings.embed_documents([embedding_input(t, m) for t, m in batch])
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

    def build(self, library, active, params, *, ingest=None, remove=None):
        physical = library["physical"]
        gen = "gen_" + uuid4().hex
        directory = self.root / physical / gen
        directory.mkdir(parents=True)
        store = self.store(physical, gen)
        counts = {}
        try:
            if ingest is not None or remove is not None:
                skip = remove or ingest["doc_id"]
                counts = {j["job_id"]: j["chunk_count"] for j in active if j["doc_id"] != skip}
                if counts:
                    for batch in self._old_batches(library, sum(j["chunk_count"] for j in active)):
                        rows = [r for r in batch if r.metadata["source"] != skip]
                        if rows:
                            store.upsert([r.id for r in rows], [r.vector for r in rows],
                                         [r.text for r in rows], [r.metadata for r in rows])
                active = [ingest] if ingest else []
            for job in active:
                counts[job["job_id"]] = self.add(store, library, job, params)
            if counts:
                self.snapshot(physical, gen, store, sum(counts.values()))
                (directory / "signature.json").write_text(json.dumps(current_signature(self.settings).to_dict()))
            return gen if counts else None, counts
        finally:
            store.close()
