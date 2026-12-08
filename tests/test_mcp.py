"""MCP 服务端（/mcp + stdio 桥接）与邻接片段读取（HybridRetriever / GET /chunks/{id}/neighbors）的单元测试。"""
import io
import json
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ragbase.api.app import create_app
from ragbase.config import Settings
from ragbase.mcp.bridge import run_stdio_bridge
from ragbase.retrieval.hybrid import HybridRetriever, UnknownSourceError
from ragbase.retrieval.pipeline import RAGPipeline
from ragbase.vectorstores.base import Record


class _FakeStore:
    """内存向量库桩：支持 iter_all 与 query。"""

    def __init__(self, records: list[Record]):
        self._records = list(records)

    def count(self) -> int:
        return len(self._records)

    def iter_all(self):
        return iter(self._records)

    def query(self, query_vector, k: int, sources=None):
        hits = self._records
        if sources is not None:
            allowed = set(sources)
            hits = [r for r in hits if r.metadata.get("source") in allowed]
        return hits[:k]

    def close(self) -> None:
        pass


class _FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class _FakeReranker:
    def __init__(self, score: float = 0.92):
        self.score = score

    def rerank_with_scores(self, query: str, docs: list[str], top_k: int):
        return [(i, self.score) for i in range(min(top_k, len(docs)))]


def _sample_records() -> list[Record]:
    return [
        Record(
            id="book1_0",
            text="第0段：挣值分析概述与基本概念。",
            metadata={
                "source": "/tmp/架构教材.pdf",
                "fid": "book1",
                "chunk_index": 0,
                "page": 9,
                "heading_path": "第11章 成本管理 > 11.1 概述",
            },
        ),
        Record(
            id="book1_1",
            text="第1段：CPI = EV / AC，当 CPI 小于 1 时表示成本超支。",
            metadata={
                "source": "/tmp/架构教材.pdf",
                "fid": "book1",
                "chunk_index": 1,
                "page": 10,
                "heading_path": "第11章 成本管理 > 11.3 挣值分析",
            },
        ),
        # 模拟去重跳过 chunk_index=2，直接到 3
        Record(
            id="book1_3",
            text="第3段：SPI = EV / PV，当 SPI 小于 1 时表示进度落后。",
            metadata={
                "source": "/tmp/架构教材.pdf",
                "fid": "book1",
                "chunk_index": 3,
                "page": 10,
                "heading_path": "第11章 成本管理 > 11.3 挣值分析",
            },
        ),
        Record(
            id="book2_0",
            text="TOGAF ADM 包含预备阶段与 A~H 阶段。",
            metadata={
                "source": "/tmp/TOGAF笔记.md",
                "fid": "book2",
                "chunk_index": 0,
            },
        ),
    ]


def _make_retriever(tmp_dir: Path) -> HybridRetriever:
    store = _FakeStore(_sample_records())
    return HybridRetriever(store, _FakeEmbeddings(), mode="hybrid", build_bm25=True, cache_dir=tmp_dir / ".bm25")


def _make_app(tmp_dir: Path, *, with_pipeline: bool = True, rerank_score: float = 0.92, api_key: str | None = None):
    settings = Settings(
        home=tmp_dir,
        db_dir=tmp_dir / "chroma",
        data_dir=tmp_dir / "data",
        cache_dir=tmp_dir / ".bm25",
        meta_file=tmp_dir / ".ingest_meta.json",
        db_path=tmp_dir / "ragbase.db",
        api_key=SecretStr(api_key) if api_key else None,
        min_score=0.7,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    def factory(_settings):
        retriever = _make_retriever(tmp_dir)
        return RAGPipeline(
            retriever=retriever,
            reranker=_FakeReranker(score=rerank_score),
            answer_chain=None,
            embeddings=_FakeEmbeddings(),
            device="cpu",
        )

    app = create_app(
        pipeline_factory=factory,
        settings=settings,
        chat_factory=lambda *_a, **_kw: None,
    )
    return app, settings, with_pipeline


def _setup_client(tmp_dir: Path, *, with_pipeline: bool = True, rerank_score: float = 0.92, api_key: str | None = None):
    import ragbase.api.app as app_module

    orig_count = app_module.collection_count
    app_module.collection_count = lambda _settings=None: 4 if with_pipeline else 0
    try:
        app, settings, _ = _make_app(tmp_dir, with_pipeline=with_pipeline, rerank_score=rerank_score, api_key=api_key)
        client = TestClient(app)
        client.__enter__()
    finally:
        app_module.collection_count = orig_count
    return client


passed = 0


def check(name: str, fn) -> None:
    global passed
    fn()
    passed += 1


# ---------------------------------------------------------------- 1. HybridRetriever 邻接与目录

def test_retriever_neighbors_and_toc():
    with tempfile.TemporaryDirectory() as tmp:
        retriever = _make_retriever(Path(tmp))

        # 中间片段：前后各 1 段（跨越 chunk_index 跳号 1 -> 3）
        docs = retriever.get_neighbor_chunks("book1_1", before=1, after=1)
        assert [d.metadata["chunk_id"] for d in docs] == ["book1_0", "book1_1", "book1_3"]
        assert [d.metadata["is_target"] for d in docs] == [False, True, False]

        # 边界片段：第 0 段往前取 2 段不越界
        edge = retriever.get_neighbor_chunks("book1_0", before=2, after=1)
        assert [d.metadata["chunk_id"] for d in edge] == ["book1_0", "book1_1"]
        assert edge[0].metadata["is_target"] is True

        # 另一本书只有 1 段
        single = retriever.get_neighbor_chunks("book2_0", before=1, after=1)
        assert [d.metadata["chunk_id"] for d in single] == ["book2_0"]

        # 未知片段 ID 抛 KeyError
        try:
            retriever.get_neighbor_chunks("not_exist")
            raise AssertionError("应抛出 KeyError")
        except KeyError:
            pass

        # 目录去重并保持出现顺序
        assert retriever.document_toc("架构教材.pdf") == [
            "第11章 成本管理 > 11.1 概述",
            "第11章 成本管理 > 11.3 挣值分析",
        ]
        assert retriever.document_toc("TOGAF笔记.md") == []
        try:
            retriever.document_toc("不存在.pdf")
            raise AssertionError("应抛出 UnknownSourceError")
        except UnknownSourceError:
            pass


# ---------------------------------------------------------------- 2. HTTP /chunks/{id}/neighbors

def test_http_neighbors():
    with tempfile.TemporaryDirectory() as tmp:
        client = _setup_client(Path(tmp))
        try:
            resp = client.get("/chunks/book1_1/neighbors?before=1&after=1")
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["target_chunk_id"] == "book1_1"
            assert data["source"] == "架构教材.pdf"
            assert [c["chunk_id"] for c in data["chunks"]] == ["book1_0", "book1_1", "book1_3"]
            assert [c["is_target"] for c in data["chunks"]] == [False, True, False]
            assert data["chunks"][1]["page"] == 11  # 0 起转 1 起

            missing = client.get("/chunks/no_such_chunk/neighbors")
            assert missing.status_code == 404
        finally:
            client.__exit__(None, None, None)

        # 索引未就绪返回 503
        empty_client = _setup_client(Path(tmp), with_pipeline=False)
        try:
            resp = empty_client.get("/chunks/book1_1/neighbors")
            assert resp.status_code == 503
        finally:
            empty_client.__exit__(None, None, None)


# ---------------------------------------------------------------- 3. HTTP /mcp Streamable HTTP

def test_mcp_protocol_and_tools():
    with tempfile.TemporaryDirectory() as tmp:
        client = _setup_client(Path(tmp), rerank_score=0.92)
        try:
            # initialize
            r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            assert r.status_code == 200
            body = r.json()
            assert body["id"] == 1
            assert body["result"]["protocolVersion"] == "2025-03-26"
            assert body["result"]["serverInfo"]["name"] == "ragbase"

            # notification -> 202
            n = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert n.status_code == 202

            # ping
            p = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "ping"})
            assert p.status_code == 200 and p.json()["result"] == {}

            # tools/list
            tl = client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            tool_names = [t["name"] for t in tl.json()["result"]["tools"]]
            assert tool_names == ["list_knowledge_bases", "search_knowledge", "get_neighbor_chunks", "list_documents"]

            # list_documents
            ld = client.post("/mcp", json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_documents", "arguments": {}}})
            ld_text = ld.json()["result"]["content"][0]["text"]
            assert "架构教材.pdf" in ld_text and "TOGAF笔记.md" in ld_text

            # search_knowledge
            sk = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"query": "CPI 成本超支", "top_k": 2}}},
            )
            sk_res = sk.json()["result"]
            assert not sk_res.get("isError")
            assert "refused=false" in sk_res["content"][0]["text"]
            assert "chunk_id=" in sk_res["content"][0]["text"]

            # search_knowledge 未知书名
            bad_src = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"query": "CPI", "sources": ["不存在.pdf"]}}},
            )
            assert bad_src.json()["result"].get("isError") is True

            # get_neighbor_chunks
            gn = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_neighbor_chunks", "arguments": {"chunk_id": "book1_1", "before": 1, "after": 1}}},
            )
            gn_text = gn.json()["result"]["content"][0]["text"]
            assert ">>> [目标片段]" in gn_text and "book1_0" in gn_text and "book1_3" in gn_text

            # resources/list & resources/read (含中文书名 URL 编码)
            rl = client.post("/mcp", json={"jsonrpc": "2.0", "id": 8, "method": "resources/list"})
            uris = [r["uri"] for r in rl.json()["result"]["resources"]]
            assert "ragbase://knowledge-bases" in uris and "ragbase://documents" in uris

            rr_docs = client.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "resources/read", "params": {"uri": "ragbase://documents"}})
            docs_json = json.loads(rr_docs.json()["result"]["contents"][0]["text"])
            assert len(docs_json) == 2

            rr_toc = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 10, "method": "resources/read", "params": {"uri": "ragbase://documents/%E6%9E%B6%E6%9E%84%E6%95%99%E6%9D%90.pdf/toc"}},
            )
            toc_text = rr_toc.json()["result"]["contents"][0]["text"]
            assert "11.3 挣值分析" in toc_text

            # prompts/list & prompts/get
            pl = client.post("/mcp", json={"jsonrpc": "2.0", "id": 11, "method": "prompts/list"})
            assert pl.json()["result"]["prompts"][0]["name"] == "rag_grounded_answer"
            pg = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 12, "method": "prompts/get", "params": {"name": "rag_grounded_answer", "arguments": {"question": "什么是 CPI？"}}},
            )
            assert "search_knowledge" in pg.json()["result"]["messages"][0]["content"]["text"]

            # batch 请求
            batch = client.post(
                "/mcp",
                json=[
                    {"jsonrpc": "2.0", "id": 20, "method": "ping"},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 21, "method": "tools/list"},
                ],
            )
            assert batch.status_code == 200
            assert [item["id"] for item in batch.json()] == [20, 21]

            # GET -> 405, DELETE -> 204
            assert client.get("/mcp").status_code == 405
            assert client.delete("/mcp").status_code == 204
        finally:
            client.__exit__(None, None, None)


def test_mcp_refusal_auth_and_empty_index():
    with tempfile.TemporaryDirectory() as tmp:
        # 低分拒答
        low_client = _setup_client(Path(tmp), rerank_score=0.2)
        try:
            r = low_client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"query": "完全无关的问题"}}},
            )
            assert "refused=true" in r.json()["result"]["content"][0]["text"]
        finally:
            low_client.__exit__(None, None, None)

        # 鉴权保护
        auth_client = _setup_client(Path(tmp), api_key="secret-mcp-key")
        try:
            assert auth_client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code == 401
            assert auth_client.get("/chunks/book1_1/neighbors").status_code == 401
            ok = auth_client.post(
                "/mcp",
                headers={"Authorization": "Bearer secret-mcp-key"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert ok.status_code == 200
        finally:
            auth_client.__exit__(None, None, None)

        # 索引未就绪时 initialize / tools/list 正常，tools/call 返回 isError=True
        empty_client = _setup_client(Path(tmp), with_pipeline=False)
        try:
            assert empty_client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 200
            call = empty_client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_documents", "arguments": {}}},
            )
            assert call.status_code == 200
            assert call.json()["result"].get("isError") is True
        finally:
            empty_client.__exit__(None, None, None)


# ---------------------------------------------------------------- 4. stdio 桥接

def test_stdio_bridge():
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        payload = json.loads(request.content.decode("utf-8"))
        if "id" not in payload:
            return httpx.Response(202)
        if payload["method"] == "boom":
            return httpx.Response(500, json={"error": "internal_error", "detail": "boom"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": {"ok": True}})

    transport = httpx.MockTransport(handler)
    lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "{not valid json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "boom"}),
    ]) + "\n"
    out = io.StringIO()
    err = io.StringIO()
    with httpx.Client(transport=transport) as http_client:
        code = run_stdio_bridge(
            url="http://127.0.0.1:8000/mcp",
            api_key="my-key",
            stdin=io.StringIO(lines),
            stdout=out,
            stderr=err,
            client=http_client,
        )
    assert code == 0
    assert all(h == "Bearer my-key" for h in seen_auth)
    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(responses) == 3  # ping + parse error + boom error（通知不输出）
    assert responses[0] == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
    assert responses[1]["error"]["code"] == -32700
    assert responses[2]["id"] == 2 and "500" in responses[2]["error"]["message"]
    assert "500" in err.getvalue()


if __name__ == "__main__":
    check("retriever_neighbors_and_toc", test_retriever_neighbors_and_toc)
    check("http_neighbors", test_http_neighbors)
    check("mcp_protocol_and_tools", test_mcp_protocol_and_tools)
    check("mcp_refusal_auth_and_empty_index", test_mcp_refusal_auth_and_empty_index)
    check("stdio_bridge", test_stdio_bridge)
    print(f"共 {passed} 项测试通过")
