"""多知识库（迁移 4、旧布局物理迁移、CRUD、双库隔离、切片预览与重建、删库级联清理、MCP 多库）单元测试。"""
import json
import sqlite3
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from ragbase.api import app as api_module
from ragbase.api.app import create_app
from ragbase.config import Settings
from ragbase.db import Database
from ragbase.db.migrations import MIGRATIONS, current_version, migrate
from ragbase.kbs import LayoutMigrationError, ensure_kb_layout
from ragbase.retrieval.hybrid import HybridRetriever
from ragbase.retrieval.pipeline import RAGPipeline
from ragbase.vectorstores.base import Hit, Record


class _MemStore:
    """可写内存向量库，支持按路径隔离与完整 upsert/delete/reset/query/iter_all。"""

    def __init__(self, location: str):
        self.location = location
        self.name = "mem"
        self._records: dict[str, Record] = {}

    def count(self) -> int:
        return len(self._records)

    def upsert(self, ids, embeddings, documents, metadatas) -> None:
        for cid, vec, text, meta in zip(ids, embeddings, documents, metadatas):
            self._records[cid] = Record(id=cid, text=text, metadata=dict(meta), vector=list(vec))

    def delete(self, ids) -> None:
        for cid in ids:
            self._records.pop(cid, None)

    def ids_where(self, *, fid=None, sources=None) -> list[str]:
        matched = []
        for cid, rec in self._records.items():
            if fid and rec.metadata.get("fid") == fid:
                matched.append(cid)
            elif sources and rec.metadata.get("source") in sources:
                matched.append(cid)
        return matched

    def all_ids(self) -> list[str]:
        return list(self._records)

    def iter_all(self, with_vectors: bool = False):
        return iter(self._records.values())

    def query(self, query_vector, k: int, sources=None):
        items = list(self._records.values())
        if sources is not None:
            allowed = set(sources)
            items = [r for r in items if r.metadata.get("source") in allowed]
        return [Hit(id=r.id, text=r.text, metadata=r.metadata, score=0.1) for r in items[:k]]

    def reset(self) -> None:
        self._records.clear()

    def close(self) -> None:
        pass


class _FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class _FakeReranker:
    def rerank_with_scores(self, query: str, docs: list[str], top_k: int):
        return [(i, 0.95) for i in range(min(top_k, len(docs)))]


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/ingest/jobs/{job_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("任务超时未结束")


passed = 0


def check(name: str, fn) -> None:
    global passed
    fn()
    passed += 1


# ---------------------------------------------------------------- 1. 迁移 4（v3 -> v4）

def test_migration_v3_to_v4():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "ragbase.db"
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        # 先只跑到 v3
        for idx, step in enumerate(MIGRATIONS[:3]):
            step(conn)
            conn.execute(f"PRAGMA user_version = {idx + 1}")
        conn.commit()
        assert current_version(conn) == 3

        # 插入 v3 旧数据
        conn.execute(
            "INSERT INTO chat_sessions (session_id, title, created_at, updated_at, message_count, committed_citations) "
            "VALUES ('s1', '旧会话', 1.0, 2.0, 2, 0)"
        )
        conn.execute(
            "INSERT INTO eval_questions (id, question, reference, created_at, updated_at) "
            "VALUES (1, '旧问题', '旧参考', '2026-01-01', '2026-01-01')"
        )
        conn.commit()

        # 升级到最新（v5）
        assert migrate(conn) == len(MIGRATIONS)
        assert migrate(conn) == len(MIGRATIONS)  # 幂等

        kbs = conn.execute(
            "SELECT id, name, collection, chunk_size, chunk_overlap, retrieval_mode, rerank_k, system_prompt FROM knowledge_bases"
        ).fetchall()
        assert len(kbs) == 1 and dict(kbs[0]) == {
            "id": "default",
            "name": "默认知识库",
            "collection": "rag",
            "chunk_size": 500,
            "chunk_overlap": 50,
            "retrieval_mode": None,
            "rerank_k": None,
            "system_prompt": None,
        }
        assert conn.execute("SELECT kb_id FROM chat_sessions WHERE session_id='s1'").fetchone()[0] == "default"
        assert conn.execute("SELECT kb_id FROM eval_questions WHERE id=1").fetchone()[0] == "default"
        conn.close()


# ---------------------------------------------------------------- 2. 旧布局物理迁移

def test_legacy_layout_migration():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        (root / "data" / "book.txt").write_text("hello", encoding="utf-8")
        (root / "chroma_db").mkdir()
        (root / "chroma_db" / "dummy").write_text("x", encoding="utf-8")
        (root / ".ingest_meta.json").write_text("{}", encoding="utf-8")
        (root / ".index_info.json").write_text("{}", encoding="utf-8")

        settings = Settings(
            _env_file=None,
            db_path=root / "ragbase.db",
            kb_root=root / "kbs",
            data_dir=root / "data",
            db_dir=root / "chroma_db",
            meta_file=root / ".ingest_meta.json",
            cache_dir=root / ".bm25_cache",
        )
        moved = ensure_kb_layout(settings)
        assert len(moved) == 4
        assert (root / "kbs" / "default" / "data" / "book.txt").is_file()
        assert (root / "kbs" / "default" / "chroma_db" / "dummy").is_file()
        assert not (root / "data").exists()

        # 第二次运行幂等
        assert ensure_kb_layout(settings) == []

        # 源与目标同时非空存在时拒绝迁移
        (root / "data").mkdir()
        (root / "data" / "conflict.txt").write_text("conflict", encoding="utf-8")
        try:
            ensure_kb_layout(settings)
            raise AssertionError("应抛出 LayoutMigrationError")
        except LayoutMigrationError:
            pass


# ---------------------------------------------------------------- 3. 多库 API 完整流程（CRUD + 隔离 + 预览 + 重建 + MCP + 删库）

def test_multi_kb_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stores: dict[str, _MemStore] = {}

        def get_store(cfg: Settings) -> _MemStore:
            key = cfg.collection
            if key not in stores:
                stores[key] = _MemStore(str(cfg.db_dir))
            return stores[key]

        def factory(cfg: Settings) -> RAGPipeline:
            store = get_store(cfg)
            retriever = HybridRetriever(store, _FakeEmbeddings(), mode="hybrid", build_bm25=True, cache_dir=cfg.cache_dir)
            return RAGPipeline(
                retriever=retriever,
                reranker=_FakeReranker(),
                answer_chain=None,
                embeddings=_FakeEmbeddings(),
                device="cpu",
            )

        settings = Settings(
            _env_file=None,
            db_path=root / "ragbase.db",
            kb_root=root / "kbs",
            min_score=0.5,
        )
        orig_count = api_module.collection_count
        api_module.collection_count = lambda cfg=None: get_store(cfg).count() if cfg is not None else 0
        try:
            app = create_app(
                pipeline_factory=factory,
                settings=settings,
                chat_factory=lambda *_a, **_kw: None,
            )
            with TestClient(app) as client:
                # 初始只有默认库
                kbs = client.get("/knowledge-bases").json()["items"]
                assert len(kbs) == 1 and kbs[0]["id"] == "default"

                # 不能删除最后一个库
                assert client.delete("/knowledge-bases/default?confirm=默认知识库").status_code == 409

                # 新建两个知识库（非法参数先校验）
                assert client.post("/knowledge-bases", json={"name": "坏库", "chunk_size": 200, "chunk_overlap": 200}).status_code == 400
                r_a = client.post("/knowledge-bases", json={"id": "alpha", "name": "阿尔法库", "description": "架构规范", "chunk_size": 300, "chunk_overlap": 30})
                assert r_a.status_code == 201, r_a.text
                r_b = client.post("/knowledge-bases", json={"id": "beta", "name": "贝塔库", "chunk_size": 500, "chunk_overlap": 50})
                assert r_b.status_code == 201, r_b.text
                # 重名冲突
                assert client.post("/knowledge-bases", json={"name": "阿尔法库"}).status_code == 409

                # 多库时不传 kb 返回 400，未知 kb 返回 404
                assert client.post("/search", json={"query": "测试"}).status_code == 400
                assert client.post("/search?kb=nope", json={"query": "测试"}).status_code == 404

                # 两个库上传同名但内容完全不同的文件
                up_a = client.post("/documents?kb=alpha", files={"file": ("note.md", "阿尔法专属内容：微服务网关设计原则。".encode("utf-8"), "text/markdown")})
                assert up_a.status_code == 202 and up_a.json()["kb_id"] == "alpha"
                assert _wait_job(client, up_a.json()["job_id"])["status"] == "succeeded"

                up_b = client.post("/documents?kb=beta", files={"file": ("note.md", "贝塔专属内容：挣值分析公式 CPI 与 SPI。".encode("utf-8"), "text/markdown")})
                assert up_b.status_code == 202 and up_b.json()["kb_id"] == "beta"
                assert _wait_job(client, up_b.json()["job_id"])["status"] == "succeeded"

                # 检索严格隔离
                res_a = client.post("/search?kb=alpha", json={"query": "网关"})
                assert res_a.status_code == 200
                assert "阿尔法专属内容" in res_a.json()["chunks"][0]["text"]
                assert "贝塔专属内容" not in res_a.json()["chunks"][0]["text"]

                res_b = client.post("/search?kb=beta", json={"query": "挣值分析"})
                assert res_b.status_code == 200
                assert "贝塔专属内容" in res_b.json()["chunks"][0]["text"]

                # 题集按库隔离
                assert client.post("/eval-questions?kb=alpha", json={"question": "A库题"}).status_code == 201
                assert client.post("/eval-questions?kb=beta", json={"question": "B库题"}).status_code == 201
                assert [q["question"] for q in client.get("/eval-questions?kb=alpha").json()["items"]] == ["A库题"]
                assert [q["question"] for q in client.get("/eval-questions?kb=beta").json()["items"]] == ["B库题"]

                # 切片预览（只读）
                prev = client.post("/knowledge-bases/alpha/chunk-preview", json={"chunk_size": 120, "chunk_overlap": 20})
                assert prev.status_code == 200, prev.text
                assert prev.json()["document"] == "note.md" and prev.json()["chunk_count"] >= 1

                # 修改切片参数 -> rebuild_required=True -> 触发重建
                patched = client.patch("/knowledge-bases/alpha", json={"chunk_size": 150, "chunk_overlap": 20})
                assert patched.status_code == 200 and patched.json()["rebuild_required"] is True
                reb = client.post("/knowledge-bases/alpha/rebuild")
                assert reb.status_code == 202 and reb.json()["kb_id"] == "alpha"
                assert _wait_job(client, reb.json()["job_id"])["status"] == "succeeded"

                # MCP 多库工具与资源
                m_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_knowledge_bases", "arguments": {}}})
                assert "alpha" in m_list.json()["result"]["content"][0]["text"]
                m_search = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"kb": "beta", "query": "挣值分析"}}},
                )
                assert "贝塔专属内容" in m_search.json()["result"]["content"][0]["text"]
                m_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "ragbase://knowledge-bases"}})
                kb_ids = [x["id"] for x in json.loads(m_res.json()["result"]["contents"][0]["text"])]
                assert "alpha" in kb_ids and "beta" in kb_ids

                # 删库：确认名不匹配 -> 400；匹配 -> 200 且级联清理
                assert client.delete("/knowledge-bases/alpha?confirm=错名字").status_code == 400
                del_a = client.delete("/knowledge-bases/alpha?confirm=阿尔法库")
                assert del_a.status_code == 200 and del_a.json()["deleted"] is True
                assert not (root / "kbs" / "alpha").exists()
                assert client.get("/knowledge-bases/alpha").status_code == 404
                # 贝塔库不受影响
                assert len(client.get("/documents?kb=beta").json()["documents"]) == 1
        finally:
            api_module.collection_count = orig_count


def test_kb_retrieval_params_and_custom_prompt():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stores: dict[str, _MemStore] = {}
        seen_modes: list[str | None] = []
        seen_prompts: list[str] = []

        class _SpyRetriever(HybridRetriever):
            def invoke(self, question, mode=None, sources=None, timings=None):
                seen_modes.append(mode)
                return super().invoke(question, mode=mode, sources=sources, timings=timings)

        def fake_pipeline_factory(kb_cfg: Settings) -> RAGPipeline:
            key = str(kb_cfg.db_dir)
            store = stores.setdefault(key, _MemStore(key))
            emb = _FakeEmbeddings()
            retriever = _SpyRetriever(store, emb, mode=kb_cfg.mode, build_bm25=True, cache_dir=kb_cfg.cache_dir)
            return RAGPipeline(retriever=retriever, reranker=_FakeReranker(), answer_chain=None, embeddings=emb, device="cpu")

        def fake_chat_factory(pipeline, kb_cfg, db=None, kb_id="default", kb_name=None, kb_description="", kb_system_prompt=None, kb_retrieval_mode=None):
            from ragbase.agent.service import make_system_prompt

            seen_prompts.append(make_system_prompt(kb_name, kb_description, custom_prompt=kb_system_prompt))
            return object()

        settings = Settings(
            _env_file=None,
            db_path=root / "ragbase.db",
            kb_root=root / "kbs",
            data_dir=root / "data",
            db_dir=root / "chroma_db",
            meta_file=root / ".ingest_meta.json",
            cache_dir=root / ".bm25_cache",
            mode="hybrid",
            rerank_k=5,
            min_score=0.7,
            context_min_score=0.95,
        )
        app = create_app(
            settings=settings,
            pipeline_factory=fake_pipeline_factory,
            chat_factory=fake_chat_factory,
        )
        orig_count = api_module.collection_count
        api_module.collection_count = lambda cfg: stores[str(cfg.db_dir)].count() if str(cfg.db_dir) in stores else 0
        try:
            with TestClient(app) as client:
                r = client.post(
                    "/knowledge-bases",
                    json={
                        "id": "policy",
                        "name": "合规制度库",
                        "description": "公司内部规章制度",
                        "retrieval_mode": "vector",
                        "rerank_k": 2,
                        "min_score": 0.98,
                        "context_min_score": 0.99,
                        "system_prompt": "你是合规顾问，请严格按条款作答。",
                    },
                )
                assert r.status_code == 201, r.text
                body = r.json()
                assert body["retrieval_mode"] == "vector"
                assert body["rerank_k"] == 2
                assert body["min_score"] == 0.98
                assert body["context_min_score"] == 0.99
                assert body["system_prompt"] == "你是合规顾问，请严格按条款作答。"
                assert body["effective"]["retrieval_mode"] == "vector"
                assert body["effective"]["rerank_k"] == 2
                assert body["effective"]["min_score"] == 0.98
                assert "合规制度库" in body["effective"]["default_system_prompt"]

                # 上传一份含多段的文档
                up = client.post(
                    "/documents?kb=policy",
                    files={"file": ("rules.md", ("# 制度\n\n" + "规章条款内容说明。" * 80).encode("utf-8"), "text/markdown")},
                )
                assert up.status_code == 202, up.text
                assert _wait_job(client, up.json()["job_id"])["status"] == "succeeded"

                # /search 未传参数 -> 使用库级 vector / rerank_k=2 / min_score=0.98（假精排返回 0.95 -> refused=True）
                seen_modes.clear()
                sr = client.post("/search?kb=policy", json={"query": "规章条款"})
                assert sr.status_code == 200, sr.text
                sdata = sr.json()
                assert seen_modes[-1] == "vector"
                assert len(sdata["chunks"]) <= 2
                assert sdata["refused"] is True

                # 请求级参数仍可覆盖库级配置
                sr2 = client.post("/search?kb=policy", json={"query": "规章条款", "mode": "hybrid", "min_score": 0.5})
                assert sr2.status_code == 200
                assert seen_modes[-1] == "hybrid"
                assert sr2.json()["refused"] is False

                # MCP search_knowledge 同样继承库级 min_score=0.98 -> refused=true
                mcp_res = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"kb": "policy", "query": "规章条款"}}},
                )
                assert "refused=true" in mcp_res.json()["result"]["content"][0]["text"]

                # 触发 get_chat 验证自定义系统提示词被传入
                app.state.registry.get_chat(app.state.kb_store.require("policy"))
                assert seen_prompts[-1] == "你是合规顾问，请严格按条款作答。"

                # PATCH 清空所有库级覆盖（传 null） -> 恢复继承全局默认且 rebuild_required=False
                cleared = client.patch(
                    "/knowledge-bases/policy",
                    json={
                        "retrieval_mode": None,
                        "rerank_k": None,
                        "min_score": None,
                        "context_min_score": None,
                        "system_prompt": None,
                    },
                )
                assert cleared.status_code == 200, cleared.text
                cdata = cleared.json()
                assert cdata["rebuild_required"] is False
                assert cdata["retrieval_mode"] is None
                assert cdata["rerank_k"] is None
                assert cdata["min_score"] is None
                assert cdata["context_min_score"] is None
                assert cdata["system_prompt"] is None
                assert cdata["effective"]["retrieval_mode"] == "hybrid"
                assert cdata["effective"]["rerank_k"] == 5
                assert cdata["effective"]["min_score"] == 0.7

                # 清空后 /search 不再拒答（0.95 >= 0.7）
                sr3 = client.post("/search?kb=policy", json={"query": "规章条款"})
                assert sr3.status_code == 200 and sr3.json()["refused"] is False

                # 文档片段浏览器 API：分页、关键词搜索、章节筛选、404 未知书名
                md_doc = (
                    "# 架构总览\n\n"
                    "## 1.1 缓存策略\n\n"
                    "| 策略 | 适用场景 |\n| --- | --- |\n| Cache-Aside | 读多写少 |\n| Write-Through | 强一致写入 |\n\n"
                    "## 1.2 限流算法\n\n"
                    "令牌桶允许突发流量，漏桶平滑输出速率。\n"
                )
                up_md = client.post(
                    "/documents?kb=policy",
                    files={"file": ("arch.md", md_doc.encode("utf-8"), "text/markdown")},
                )
                assert up_md.status_code == 202, up_md.text
                assert _wait_job(client, up_md.json()["job_id"])["status"] == "succeeded"

                br = client.get("/documents/arch.md/chunks?kb=policy&limit=10")
                assert br.status_code == 200, br.text
                bdata = br.json()
                assert bdata["name"] == "arch.md"
                assert bdata["total"] >= 2 and bdata["filtered_total"] == bdata["total"]
                assert "架构总览 > 1.1 缓存策略" in bdata["toc"]
                assert "架构总览 > 1.2 限流算法" in bdata["toc"]

                # 按关键词筛选
                br_q = client.get("/documents/arch.md/chunks?kb=policy&q=令牌桶")
                assert br_q.status_code == 200 and br_q.json()["filtered_total"] == 1
                assert "令牌桶" in br_q.json()["chunks"][0]["text"]

                # 按章节筛选
                br_h = client.get("/documents/arch.md/chunks", params={"kb": "policy", "heading": "架构总览 > 1.1 缓存策略"})
                assert br_h.status_code == 200 and br_h.json()["filtered_total"] >= 1
                assert all(c["heading_path"] == "架构总览 > 1.1 缓存策略" for c in br_h.json()["chunks"])

                # 未知文档 -> 404
                assert client.get("/documents/not-exists.md/chunks?kb=policy").status_code == 404

                # chat 已被 invalidate，再次 get_chat 恢复默认模板
                app.state.registry.get_chat(app.state.kb_store.require("policy"))
                assert "你是知识库「合规制度库」的问答助手" in seen_prompts[-1]
        finally:
            api_module.collection_count = orig_count


if __name__ == "__main__":
    check("migration_v3_to_v4", test_migration_v3_to_v4)
    check("legacy_layout_migration", test_legacy_layout_migration)
    check("multi_kb_end_to_end", test_multi_kb_end_to_end)
    check("kb_retrieval_params_and_custom_prompt", test_kb_retrieval_params_and_custom_prompt)
    print(f"共 {passed} 项测试通过")
