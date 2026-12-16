"""多库召回。批量读取库状态、跨库共享单次查询向量、多库并发锁外召回、复用精排连接池。"""
import copy
import json
import time

from ragbase.internal.index import citation
from ragbase.internal.service import Failure
from ragbase.models.api_client import ProviderError, measure_usage
from ragbase.models.factory import create_reranker

_DEFAULT_CREATE_RERANKER = create_reranker


class QueryVector:
    def __init__(self, vector):
        self.vector = vector

    def embed_query(self, text):
        return self.vector


def libraries(service, request):
    rows = service.libraries(request.workspace_id, request.kb_ids)
    if any(row["cleaning"] for row in rows):
        raise Failure(409, "KB_BUSY")
    if any(row["physical"] in service.invalid for row in rows):
        raise Failure(503, "INDEX_UNAVAILABLE")
    return rows


def check(service, request, rows):
    current = libraries(service, request)
    if any((old["physical"], old["generation"]) != (new["physical"], new["generation"])
           for old, new in zip(rows, current)):
        raise Failure(409, "KB_BUSY")


def recall(service, request, rows):
    modes = [json.loads(row["config"])["retrieval_mode"] for row in rows]
    index = service.index
    vector = None
    if any(row["generation"] and mode != "bm25" for row, mode in zip(rows, modes)):
        vector = index.embeddings.embed_queries([request.query])[0]

    # 批量读取所有待查库的生效任务，并将 SQL 校验放在锁外/短锁内完成。
    with index.lock:
        check(service, request, rows)
    active_map = service.active_many([row["physical"] for row in rows])

    def _recall_one(row, mode):
        active = active_map.get(row["physical"], [])
        if not active and not row["generation"]:
            return []
        revisions = {j["doc_id"]: j["revision"] for j in active}
        total_chunks = sum(j["chunk_count"] for j in active)
        need_bm25 = mode != "vector"
        items = []
        # acquire 只在获取/加载快照并增减引用计数时持锁，向量库查询和 BM25 召回在锁外并发执行。
        with index.acquire(row, total_chunks, need_bm25=need_bm25) as base_reader:
            reader = copy.copy(base_reader)
            reader.embeddings = QueryVector(vector)
            for doc in reader.invoke(request.query, mode=mode):
                m = doc.metadata
                if (m["physical"] != row["physical"] or m["kb_id"] != row["kb"]
                        or revisions.get(m["source"]) != m["revision"]):
                    raise Failure(503, "INDEX_UNAVAILABLE")
                key = (row["physical"], m["source"], m["revision"], m["chunk_id"])
                items.append((
                    key,
                    dict(**citation(doc), score=m["rrf_score"], vec_rank=m["vec_rank"], bm25_rank=m["bm25_rank"]),
                ))
        return items

    unique = {}
    if len(rows) <= 1:
        for row, mode in zip(rows, modes):
            for key, item in _recall_one(row, mode):
                unique[key] = item
    else:
        futures = [service.recall_pool.submit(_recall_one, row, mode) for row, mode in zip(rows, modes)]
        for future in futures:
            for key, item in future.result():
                unique[key] = item
    return list(unique.values())


def rank(settings, request, candidates, *, shared_reranker=None):
    results = [dict(c) for c in candidates]
    if results and settings.reranker_provider == "api":
        # 复用服务级精排 HTTP 连接池；若测试 patch 了 create_reranker 则尊重 patch。
        if shared_reranker is not None and create_reranker is _DEFAULT_CREATE_RERANKER:
            scores = shared_reranker.rerank_with_scores(request.query, [c["content"] for c in results], len(results))
        else:
            reranker = create_reranker(settings)
            try:
                scores = reranker.rerank_with_scores(request.query, [c["content"] for c in results], len(results))
            finally:
                client = getattr(reranker, "_client", None)
                if client is not None:
                    client.close()
        if len(scores) != len(results):
            raise Failure(503, "PROVIDER_UNAVAILABLE")
        for i, score in scores:
            if not 0 <= score <= 1:
                raise Failure(422, "SCORE_UNAVAILABLE")
            results[i]["score"] = score
    results.sort(key=lambda c: (-c["score"], c["kb_id"], c["doc_id"], c["chunk_id"]))
    return [c for c in results if c["score"] >= request.score_threshold][:request.top_k]


def retrieve(service, request, start):
    settings = service.settings
    with measure_usage() as usage:
        rows = libraries(service, request)
        rerank = settings.reranker_provider == "api"
        if not rerank and request.score_threshold:
            raise Failure(422, "SCORE_UNAVAILABLE")
        try:
            candidates = recall(service, request, rows)
            if time.monotonic() - start >= settings.internal_timeout:
                raise Failure(504, "RETRIEVAL_TIMEOUT")
            chunks = rank(settings, request, candidates, shared_reranker=service.index.reranker)
        except ProviderError as exc:
            if exc.timeout:
                raise Failure(504, "RETRIEVAL_TIMEOUT") from exc
            raise Failure(503, "PROVIDER_UNAVAILABLE") from exc
        except Failure:
            raise
        except Exception as exc:
            raise Failure(503, "INDEX_UNAVAILABLE") from exc
        with service.index.lock:
            check(service, request, rows)
        result = dict(refused=not chunks, chunks=chunks, score_type="rerank" if rerank else "rrf",
                      took_ms=int((time.monotonic() - start) * 1000), usage=usage)
        if not chunks:
            result["reason"] = "BELOW_THRESHOLD" if candidates else "NO_HITS"
        if request.debug:
            result["candidates"] = candidates
        return result
