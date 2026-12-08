"""混合检索：向量召回 + BM25 关键词召回，用 RRF（倒数排名融合）合并。

- 向量路：查向量库（ragbase.vectorstores，Chroma / Qdrant 通用），拿到片段 ID。
- BM25 路：启动时从向量库取出全部片段文本，用 jieba 分词后建 bm25s 索引。
  分词输入 = 章节路径（heading_path，若有）+ 正文。分词结果缓存在 .bm25_cache/，
  缓存键包含全部片段的内容摘要：入库 / 删除 / 章节标题变化后自动失效，旧缓存文件会被清掉。
- 索引快照：BM25 索引、语料和“书目录”打包成不可变的 _Snapshot，整体替换一个引用即可原子切换。
  入库完成后 refresh() 先建好新快照再替换，正在进行的检索始终看到完整的旧快照或新快照。
- 按书过滤（sources）：向量路让向量库按 source 过滤，BM25 路用 bm25s 的 weight_mask。
- RRF 只看排名不看分数，所以不需要对向量距离 / 相似度和 BM25 分数做归一化（也因此换向量库后端只要排序正确即可）。
"""
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import bm25s
import jieba
import numpy as np
from langchain_core.documents import Document

from ragbase.config import get_settings, userdict_file
from ragbase.ingest.common import bm25_input
from ragbase.vectorstores.base import VectorStore

logger = logging.getLogger(__name__)

TOKENIZER_VERSION = "3"  # 分词规则（停用词、过滤逻辑、分词输入含章节路径等）变化时递增，使缓存失效
RRF_K = 60

MODES = ("vector", "bm25", "hybrid")

# 只放高频虚词和疑问词；BM25 的 IDF 本身会压低常见词，不需要大停用词表。
STOPWORDS = frozenset(
    "的 了 是 在 和 与 及 或 吗 呢 吧 啊 什么 如何 哪些 怎么 怎样 为什么 是否 "
    "有 对 等 并 把 被 从 到 之 其 这 那 个 将 可以 以及 一个 进行".split()
)
_TOKEN_CHAR = re.compile(r"[0-9a-z一-鿿]")
# PDF 抽取常把缩写拆成单字母（"T O G A F"），合并回 "togaf" 才能被检索到
_SPACED_LETTERS = re.compile(r"\b(?:[a-z] ){2,}[a-z]\b")

jieba.setLogLevel(logging.WARNING)
_tokenizer: jieba.Tokenizer | None = None


def _get_tokenizer() -> jieba.Tokenizer:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = jieba.Tokenizer()
        userdict = userdict_file()  # 项目主目录（RAG_HOME）下的 bm25_userdict.txt；放在 data/ 下会被当文档入库
        if userdict.exists():
            _tokenizer.load_userdict(str(userdict))
    return _tokenizer


def tokenize(text: str) -> list[str]:
    """索引和查询共用的分词：jieba 搜索模式 + 小写 + 去标点/停用词。

    英文单词、数字、缩写（TOGAF、ISO 9001）按原样保留为小写 token；
    单个 ASCII 字符（OCR 噪声、选项 A/B/C）丢弃；
    被空格拆开的 3 个以上单字母（"T O G A F"）先合并再分词。
    """
    text = _SPACED_LETTERS.sub(lambda m: m.group().replace(" ", ""), text.lower())
    tokens = []
    for token in _get_tokenizer().cut_for_search(text):
        token = token.strip()
        if not token or not _TOKEN_CHAR.search(token) or token in STOPWORDS:
            continue
        if len(token) == 1 and token.isascii():
            continue
        tokens.append(token)
    return tokens


def rrf_fuse(
    ranked_id_lists: list[list[str]],
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """倒数排名融合：score(id) = Σ weight / (k + rank)，rank 从 1 开始。

    返回按融合分数从高到低排序的 (id, score)；分数相同时保持先出现者在前。
    """
    weights = weights or [1.0] * len(ranked_id_lists)
    scores: dict[str, float] = {}
    for ids, weight in zip(ranked_id_lists, weights):
        for rank, doc_id in enumerate(ids, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def _file_digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else "-"


def _cache_key(ids: list[str], texts: list[str]) -> str:
    """缓存键：分词版本 + 片段数 + 全部片段（ID + 分词输入）的内容摘要 + 用户词典。

    用内容摘要而不是入库元数据文件：不管片段是怎么改的（入库、删除、章节标题变化），
    只要分词输入变了键就变，不会读到过期缓存。
    """
    digest = hashlib.md5()
    for doc_id, text in zip(ids, texts):
        digest.update(doc_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\1")
    raw = f"{TOKENIZER_VERSION}|{len(ids)}|{digest.hexdigest()}|{_file_digest(userdict_file())}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def tokenize_corpus(
    ids: list[str], texts: list[str], cache_dir: Path | None = None
) -> tuple[list[list[str]], bool]:
    """分词整个语料（texts 是已拼好章节路径的分词输入），优先读缓存。返回 (分词结果, 是否命中缓存)。

    写入新缓存时清掉目录里所有旧的 tokens-*.json 和残留的 .tmp，所以缓存目录里始终最多一份有效缓存。
    """
    cache_dir = Path(cache_dir or get_settings().cache_dir)  # 缺省为配置里的 cache_dir（.bm25_cache/）
    cache_file = cache_dir / f"tokens-{_cache_key(ids, texts)}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached["ids"] == ids:
                return cached["tokens"], True
        except (OSError, ValueError, KeyError):
            pass  # 缓存损坏就重建

    corpus_tokens = [tokenize(text) for text in texts]
    cache_dir.mkdir(parents=True, exist_ok=True)
    for old in [*cache_dir.glob("tokens-*.json"), *cache_dir.glob("tokens-*.tmp")]:
        old.unlink(missing_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"ids": ids, "tokens": corpus_tokens}, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(cache_file)
    return corpus_tokens, False


class UnknownSourceError(ValueError):
    """sources 里有索引中不存在的书名；unknown 是不存在的名字，valid 是全部可选书名。"""

    def __init__(self, unknown: list[str], valid: list[str]):
        super().__init__(f"未知的书名：{unknown}；可选：{valid}")
        self.unknown = unknown
        self.valid = valid


@dataclass(frozen=True)
class _Snapshot:
    """某一时刻的索引快照。构建后不再修改；换索引就是整体替换 HybridRetriever._snapshot 这一个引用。"""

    ids: list[str]
    corpus: dict[str, tuple[str, dict]]  # chunk_id -> (正文, 元数据)
    bm25: object | None  # bm25s.BM25；未构建 BM25 时为 None
    built_at: float  # time.time()
    build_seconds: float
    cache_hit: bool | None
    sources: dict[str, tuple[str, ...]]  # 书名（source 的 basename）-> 元数据里 source 的原始取值（旧索引是绝对路径）
    positions: dict[str, np.ndarray]  # source 原始取值 -> 其片段在 ids 里的下标
    catalog: tuple[dict, ...]  # 每本书的统计：name / chunk_count / heading_chunks / has_headings
    doc_chunks: dict[str, tuple[str, ...]]  # 文档分组键（fid 或 source）-> 按 chunk_index 升序排列的 chunk_id
    name_chunks: dict[str, tuple[str, ...]]  # 书名（basename）-> 按 chunk_index 升序排列的 chunk_id
    chunk_pos: dict[str, tuple[str, int]]  # chunk_id -> (文档分组键, 在 doc_chunks 中的下标)
    doc_toc: dict[str, tuple[str, ...]]  # 书名（basename）-> 按文档顺序去重的章节路径（heading_path）


def _chunk_sort_key(doc_id: str, metadata: dict) -> tuple[int, int, str]:
    """同一文档内片段排序键：优先按 chunk_index 升序，缺失时回退到页码与 ID。"""
    raw_idx = metadata.get("chunk_index")
    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
        return (0, raw_idx, doc_id)
    raw_page = metadata.get("page")
    page = raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else 0
    return (1, page, doc_id)


def _build_snapshot(store: VectorStore, with_bm25: bool, cache_dir: Path | None) -> _Snapshot:
    """从向量库取全部片段，建语料、书目录，并按需分词（或读缓存）建 BM25 索引。

    片段按 ID 排序：不同后端遍历顺序不同（Chroma 按写入顺序，Qdrant 按点 ID），排序后语料顺序、
    BM25 同分时的先后和分词缓存键都与后端无关，换后端（含 migrate-store 迁移）后缓存仍然有效。
    """
    start = time.perf_counter()
    records = sorted(store.iter_all(), key=lambda record: record.id)
    ids = [record.id for record in records]
    documents = [record.text for record in records]
    metadatas = [record.metadata or {} for record in records]
    corpus = {doc_id: (text, metadata) for doc_id, text, metadata in zip(ids, documents, metadatas)}

    source_values: dict[str, dict[str, None]] = {}
    positions: dict[str, list[int]] = {}
    stats: dict[str, dict] = {}
    grouped_chunks: dict[str, list[tuple[tuple[int, int, str], str, str, str | None]]] = {}
    for position, (doc_id, metadata) in enumerate(zip(ids, metadatas)):
        source = metadata.get("source")
        name = ""
        if isinstance(source, str) and source:
            name = os.path.basename(source)
            source_values.setdefault(name, {})[source] = None
            positions.setdefault(source, []).append(position)
            entry = stats.setdefault(name, {"name": name, "chunk_count": 0, "heading_chunks": 0})
            entry["chunk_count"] += 1
            if metadata.get("heading_path"):
                entry["heading_chunks"] += 1
        group_key = str(metadata.get("fid") or source or "")
        if group_key:
            heading = metadata.get("heading_path")
            grouped_chunks.setdefault(group_key, []).append(
                (_chunk_sort_key(doc_id, metadata), doc_id, name, heading if isinstance(heading, str) and heading else None)
            )
    doc_chunks: dict[str, tuple[str, ...]] = {}
    name_grouped: dict[str, list[tuple[tuple[int, int, str], str]]] = {}
    chunk_pos: dict[str, tuple[str, int]] = {}
    toc_by_name: dict[str, dict[str, None]] = {}
    for group_key, items in grouped_chunks.items():
        items.sort(key=lambda item: item[0])
        ordered_ids = tuple(item[1] for item in items)
        doc_chunks[group_key] = ordered_ids
        for idx, (sort_key, doc_id, name, heading) in enumerate(items):
            chunk_pos[doc_id] = (group_key, idx)
            if name:
                name_grouped.setdefault(name, []).append((sort_key, doc_id))
                if heading:
                    toc_by_name.setdefault(name, {})[heading] = None
    name_chunks: dict[str, tuple[str, ...]] = {}
    for name, items in name_grouped.items():
        items.sort(key=lambda item: item[0])
        name_chunks[name] = tuple(item[1] for item in items)
    doc_toc = {name: tuple(headings) for name, headings in toc_by_name.items()}
    catalog = tuple(
        {**entry, "has_headings": entry["heading_chunks"] > 0}
        for _, entry in sorted(stats.items())
    )

    bm25, cache_hit = None, None
    if with_bm25 and ids:
        index_texts = [bm25_input(text, metadata) for text, metadata in zip(documents, metadatas)]
        corpus_tokens, cache_hit = tokenize_corpus(ids, index_texts, cache_dir)
        bm25 = bm25s.BM25()
        bm25.index(corpus_tokens, show_progress=False)
    seconds = time.perf_counter() - start
    logger.info(
        "索引快照就绪：%d 个片段，%d 本书，BM25 %s，用时 %.1fs%s",
        len(ids),
        len(catalog),
        "已构建" if bm25 is not None else "未构建",
        seconds,
        "" if cache_hit is None else f"（分词缓存{'命中' if cache_hit else '未命中'}）",
    )
    return _Snapshot(
        ids=ids,
        corpus=corpus,
        bm25=bm25,
        built_at=time.time(),
        build_seconds=seconds,
        cache_hit=cache_hit,
        sources={name: tuple(values) for name, values in source_values.items()},
        positions={source: np.asarray(indexes, dtype=np.int64) for source, indexes in positions.items()},
        catalog=catalog,
        doc_chunks=doc_chunks,
        name_chunks=name_chunks,
        chunk_pos=chunk_pos,
        doc_toc=doc_toc,
    )


class HybridRetriever:
    """向量 / BM25 / 混合三种检索模式，.invoke(question, mode=None, sources=None) 返回 Document 列表。

    构造时的 mode 是默认模式，invoke 可按次覆盖；用到 BM25 的模式要求索引已构建
    （mode != "vector" 或 build_bm25=True 时构建，否则 invoke 会抛出明确错误）。
    sources 是书名（文件 basename）列表，只在这些书里检索；书名必须是 catalog() 里列出的，否则抛 UnknownSourceError。

    每个返回的 Document.metadata 额外带有：
    rrf_score（融合分数）、vec_rank / bm25_rank（1 起的路内排名，未命中为 None）、chunk_id。

    入库后调用 refresh() 重建快照；可从任意线程调用，调用期间检索照常使用旧快照。
    """

    def __init__(
        self,
        store: VectorStore,
        embeddings,
        mode: str = "hybrid",
        per_route_k: int = 30,
        final_k: int = 20,
        build_bm25: bool | None = None,
        cache_dir: Path | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一，收到 {mode!r}")
        self.store = store
        self.embeddings = embeddings
        self.mode = mode
        self.per_route_k = per_route_k
        self.final_k = final_k
        self.cache_dir = cache_dir
        self._snapshot: _Snapshot | None = None
        self._build_lock = threading.Lock()  # 同一时刻只建一个快照
        if build_bm25 is None:
            build_bm25 = mode != "vector"
        self._with_bm25 = build_bm25
        if build_bm25:
            self._snapshot = _build_snapshot(store, True, cache_dir)

    @property
    def bm25_ready(self) -> bool:
        snapshot = self._snapshot
        return snapshot is not None and snapshot.bm25 is not None

    @property
    def bm25_built_at(self) -> float | None:
        """当前 BM25 索引的构建时间（Unix 时间戳）；未构建为 None。"""
        snapshot = self._snapshot
        return snapshot.built_at if snapshot is not None and snapshot.bm25 is not None else None

    @property
    def bm25_chunk_count(self) -> int | None:
        """当前 BM25 索引覆盖的片段数；未构建为 None。"""
        snapshot = self._snapshot
        return len(snapshot.ids) if snapshot is not None and snapshot.bm25 is not None else None

    @property
    def build_seconds(self) -> float:
        return self._snapshot.build_seconds if self._snapshot is not None else 0.0

    @property
    def cache_hit(self) -> bool | None:
        return self._snapshot.cache_hit if self._snapshot is not None else None

    def refresh(self) -> None:
        """重新读取向量库并建新快照，建好后原子替换；失败时保留旧快照并抛出异常。"""
        with self._build_lock:
            new_snapshot = _build_snapshot(self.store, self._with_bm25, self.cache_dir)
            self._snapshot = new_snapshot  # 单个引用赋值：读者要么看到旧快照，要么看到新快照

    def _catalog_snapshot(self) -> _Snapshot:
        """取快照；纯向量检索器（没建 BM25）第一次需要书目录时才惰性建一份只含语料的快照。"""
        snapshot = self._snapshot
        if snapshot is None:
            with self._build_lock:
                if self._snapshot is None:
                    self._snapshot = _build_snapshot(self.store, self._with_bm25, self.cache_dir)
                snapshot = self._snapshot
        return snapshot

    def catalog(self) -> list[dict]:
        """索引中的书：[{name, chunk_count, heading_chunks, has_headings}]，按书名排序。"""
        return [dict(entry) for entry in self._catalog_snapshot().catalog]

    def document_toc(self, name: str) -> list[str]:
        """返回指定书名（basename）按文档顺序去重的章节路径列表；未知书名抛 UnknownSourceError。"""
        snapshot = self._catalog_snapshot()
        if name not in snapshot.sources:
            raise UnknownSourceError([name], sorted(snapshot.sources))
        return list(snapshot.doc_toc.get(name, ()))

    def list_document_chunks(
        self,
        name: str,
        *,
        q: str | None = None,
        heading: str | None = None,
        page: int | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[Document], int, int, list[str]]:
        """按文档顺序分页浏览指定文档的索引片段，支持按关键词、章节路径和页码（1 起）筛选。

        返回 (当前页片段列表, 文档总片段数, 筛选后总数, 文档章节目录)；未知书名抛 UnknownSourceError。
        """
        snapshot = self._catalog_snapshot()
        if name not in snapshot.sources:
            raise UnknownSourceError([name], sorted(snapshot.sources))
        all_ids = snapshot.name_chunks.get(name, ())
        toc = list(snapshot.doc_toc.get(name, ()))
        q_norm = (q or "").strip().lower()
        heading_norm = (heading or "").strip()
        target_page = page - 1 if isinstance(page, int) else None

        matched_ids: list[str] = []
        for cid in all_ids:
            text, meta = snapshot.corpus[cid]
            if target_page is not None and meta.get("page") != target_page:
                continue
            if heading_norm:
                hp = meta.get("heading_path") or ""
                if hp != heading_norm and not hp.startswith(heading_norm + " > "):
                    continue
            if q_norm:
                hp_lower = (meta.get("heading_path") or "").lower()
                if q_norm not in text.lower() and q_norm not in hp_lower:
                    continue
            matched_ids.append(cid)

        sliced = matched_ids[offset : offset + limit]
        docs = [
            Document(
                page_content=snapshot.corpus[cid][0],
                metadata={**snapshot.corpus[cid][1], "chunk_id": cid},
            )
            for cid in sliced
        ]
        return docs, len(all_ids), len(matched_ids), toc

    def get_neighbor_chunks(self, chunk_id: str, before: int = 1, after: int = 1) -> list[Document]:
        """按文档顺序返回指定片段及其前后相邻片段（同文档内，含目标片段本身）。

        before / after 为向前 / 向后各取多少个相邻片段（>= 0）；目标片段的 metadata 额外带 is_target=True。
        片段不存在时抛 KeyError。
        """
        if before < 0 or after < 0:
            raise ValueError("before 与 after 不能为负数")
        snapshot = self._catalog_snapshot()
        if chunk_id not in snapshot.corpus:
            raise KeyError(f"未知的片段 ID：{chunk_id}")
        pos_info = snapshot.chunk_pos.get(chunk_id)
        if pos_info is None:
            text, metadata = snapshot.corpus[chunk_id]
            return [Document(page_content=text, metadata={**metadata, "chunk_id": chunk_id, "is_target": True})]
        group_key, idx = pos_info
        ordered_ids = snapshot.doc_chunks[group_key]
        start = max(0, idx - before)
        end = min(len(ordered_ids), idx + after + 1)
        result = []
        for neighbor_id in ordered_ids[start:end]:
            text, metadata = snapshot.corpus[neighbor_id]
            result.append(
                Document(
                    page_content=text,
                    metadata={**metadata, "chunk_id": neighbor_id, "is_target": neighbor_id == chunk_id},
                )
            )
        return result

    def resolve_sources(self, names: list[str]) -> list[str]:
        """书名（basename）-> 元数据里 source 的原始取值（旧索引是绝对路径，所以不能自己拼）。"""
        return self._resolve(self._catalog_snapshot(), names)

    @staticmethod
    def _resolve(snapshot: _Snapshot, names: list[str]) -> list[str]:
        unknown = [name for name in dict.fromkeys(names) if name not in snapshot.sources]
        if unknown:
            raise UnknownSourceError(unknown, sorted(snapshot.sources))
        values: dict[str, None] = {}
        for name in names:
            values.update(dict.fromkeys(snapshot.sources[name]))
        return list(values)

    def _vector_route(
        self, question: str, k: int, allowed: list[str] | None, timings: dict | None = None
    ) -> list[tuple[str, str, dict]]:
        if timings is None:
            hits = self.store.query(self.embeddings.embed_query(question), k, sources=allowed)
        else:  # 分阶段计时（ragbase diagnose）：向量化与向量库查询分开记
            start = time.perf_counter()
            query_vector = self.embeddings.embed_query(question)
            middle = time.perf_counter()
            hits = self.store.query(query_vector, k, sources=allowed)
            timings["embed"] = middle - start
            timings["vector_search"] = time.perf_counter() - middle
        return [(hit.id, hit.text, hit.metadata or {}) for hit in hits]

    @classmethod
    def _bm25_route_timed(
        cls, snapshot: _Snapshot, question: str, k: int, allowed: list[str] | None, timings: dict | None
    ) -> list[tuple[str, str, dict]]:
        """_bm25_route，timings 不为 None 时把整路耗时（含分词）记到 timings["bm25"]。"""
        if timings is None:
            return cls._bm25_route(snapshot, question, k, allowed)
        start = time.perf_counter()
        hits = cls._bm25_route(snapshot, question, k, allowed)
        timings["bm25"] = time.perf_counter() - start
        return hits

    @staticmethod
    def _bm25_route(
        snapshot: _Snapshot, question: str, k: int, allowed: list[str] | None
    ) -> list[tuple[str, str, dict]]:
        query_tokens = tokenize(question)
        if not query_tokens:
            return []
        weight_mask = None
        if allowed is None:
            k = min(k, len(snapshot.ids))
        else:
            # 0/1 掩码：不在所选书里的片段得分被乘成 0，下面的 score <= 0 过滤会把它们去掉
            weight_mask = np.zeros(len(snapshot.ids), dtype=np.float32)
            for source in allowed:
                weight_mask[snapshot.positions[source]] = 1.0
            k = min(k, int(weight_mask.sum()))  # k 不能超过过滤后的语料大小
        if k <= 0:
            return []
        indices, scores = snapshot.bm25.retrieve(
            [query_tokens], k=k, show_progress=False, n_threads=1, weight_mask=weight_mask
        )
        hits = []
        for index, score in zip(indices[0], scores[0]):
            if score <= 0:  # 查询词都不在（过滤后的）语料里时，bm25s 会返回全 0 分的无关片段
                continue
            doc_id = snapshot.ids[int(index)]
            text, metadata = snapshot.corpus[doc_id]
            hits.append((doc_id, text, metadata))
        return hits

    def invoke(
        self,
        question: str,
        mode: str | None = None,
        sources: list[str] | None = None,
        timings: dict | None = None,
    ) -> list[Document]:
        """召回并融合。timings 不为 None 时，各阶段耗时（秒）写进该 dict，没跑的阶段不写：
        embed（向量化查询）、vector_search（向量库查询）、bm25（BM25 整路，含分词）、fuse（RRF 融合 + 组装 Document）。
        timings 为 None（默认）时不计时，行为与之前完全一致。
        """
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一，收到 {mode!r}")
        snapshot = self._snapshot  # 只取一次：整个调用用同一份快照，即使中途被 refresh 替换也不受影响
        if mode != "vector" and (snapshot is None or snapshot.bm25 is None):
            raise RuntimeError(f"mode={mode!r} 需要 BM25 索引，但构造时未构建（请用 build_bm25=True）")
        allowed = None
        if sources:
            snapshot = snapshot or self._catalog_snapshot()
            allowed = self._resolve(snapshot, sources)
        routes: list[tuple[str, list[tuple[str, str, dict]]]] = []
        if mode == "vector":
            routes.append(("vec", self._vector_route(question, self.final_k, allowed, timings)))
        elif mode == "bm25":
            routes.append(("bm25", self._bm25_route_timed(snapshot, question, self.final_k, allowed, timings)))
        else:
            routes.append(("vec", self._vector_route(question, self.per_route_k, allowed, timings)))
            routes.append(("bm25", self._bm25_route_timed(snapshot, question, self.per_route_k, allowed, timings)))

        fuse_start = time.perf_counter() if timings is not None else 0.0
        ranks: dict[str, dict[str, int]] = {"vec": {}, "bm25": {}}
        content: dict[str, tuple[str, dict]] = {}
        for name, hits in routes:
            for rank, (doc_id, text, metadata) in enumerate(hits, 1):
                ranks[name][doc_id] = rank
                content.setdefault(doc_id, (text, metadata))

        fused = rrf_fuse([[hit[0] for hit in hits] for _, hits in routes])
        documents = []
        for doc_id, score in fused[: self.final_k]:
            text, metadata = content[doc_id]
            documents.append(Document(
                page_content=text,
                metadata={
                    **metadata,
                    "chunk_id": doc_id,
                    "rrf_score": score,
                    "vec_rank": ranks["vec"].get(doc_id),
                    "bm25_rank": ranks["bm25"].get(doc_id),
                },
            ))
        if timings is not None:
            timings["fuse"] = time.perf_counter() - fuse_start
        return documents
