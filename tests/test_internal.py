"""托管版协议与隔离验收，全部使用临时目录和合成文档。"""
import os
import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

for key in list(os.environ):
    if key.startswith(("RAG_", "ARK_")):
        del os.environ[key]
home = tempfile.TemporaryDirectory()
os.environ["RAG_HOME"] = home.name
from ragbase.config import InternalSettings, block_local_ml_imports

block_local_ml_imports()
from ragbase.internal.api import create_app

TOKEN = uuid4().hex
BASE = "/internal/v1/kb"
KB = BASE + "/kb_manual"
BODY = {"kb_id": "kb_manual", "name": "手册"}


def settings(root, **updates):
    values = dict(internal_enabled=True, internal_token=TOKEN, internal_root=root,
                  embedding_provider="openai", reranker_provider="api",
                  embedding_base_url="http://127.0.0.1:1", reranker_base_url="http://127.0.0.1:1",
                  max_upload_mb=1, llm_max_retries=0)
    return InternalSettings(_env_file=None, **(values | updates))


def headers(ws="ws_a", key=None):
    return {"X-Internal-Token": TOKEN, "X-Workspace-Id": ws, "Idempotency-Key": key or uuid4().hex}


def test_a01():
    with tempfile.TemporaryDirectory() as root:
        for changes in (dict(internal_enabled=False), dict(internal_token=None),
                        dict(internal_token="change-me"), dict(internal_root=home.name),
                        dict(vector_store="qdrant"), dict(embedding_provider="local")):
            try:
                create_app(settings(root, **changes))
            except ValueError:
                continue
            raise AssertionError(changes)
        with TestClient(create_app(settings(root, api_key="old"))) as c:
            before = list(Path(root).rglob("*"))
            for h in ({}, {"X-Internal-Token": "old"}, {"X-API-Key": "old"}):
                r = c.post(KB + "/documents", headers=h, files={"file": ("a.txt", b"test")})
                assert r.status_code == 401 and r.json()["error_key"] == "INTERNAL_UNAUTHORIZED"
            assert before == list(Path(root).rglob("*"))
            assert c.get(KB, headers={"X-Internal-Token": TOKEN}).status_code == 422
            assert c.post(BASE, headers=headers(), json=BODY | {"workspace_id": "ws_b"}).status_code == 403
            for route in ("/search", "/knowledge-bases", "/diagnose", "/mcp", "/chat", "/docs"):
                assert c.get(route, headers=headers()).status_code == 404


def test_a02_a03():
    with tempfile.TemporaryDirectory() as root:
        with TestClient(create_app(settings(root))) as c:
            a, b = headers(), headers("ws_b")
            first = c.post(BASE, headers=a, json=BODY)
            assert first.status_code == 201, first.text
            assert c.post(BASE, headers=a, json=BODY).json() == first.json()
            assert c.post(BASE, headers=a, json=BODY | {"name": "不同"}).status_code == 409
            assert c.get(KB, headers=b).status_code == 404
            assert c.delete(KB, headers=b).status_code == 404
            other = c.post(BASE, headers=b, json=BODY).json()
            assert other["external_collection_id"] != first.json()["external_collection_id"]
            assert c.patch(KB, headers=b, json={"name": "改名"}).json()["name"] == "改名"
            assert c.get(KB, headers=a).json()["name"] == BODY["name"]
            assert c.patch(KB, headers=a, json={"chunk_size": 222}).status_code == 422
            assert c.delete(KB, headers=a).json()["deleted"]
            assert c.get(KB, headers=b).status_code == 200
        with TestClient(create_app(settings(root))) as c:
            assert c.delete(KB, headers=a).json()["deleted"]
            assert c.post(BASE, headers=headers(), json=BODY).status_code == 409
            assert c.get(KB, headers=b).json()["name"] == "改名"


import io
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nexusflow_stub import stub

DOC = KB + "/documents/doc_one"
JOBS = "/internal/v1/jobs/"


@contextmanager
def sandbox(**updates):
    with tempfile.TemporaryDirectory() as root, stub() as server:
        config = settings(root, embedding_base_url=server.url, reranker_base_url=server.url, **updates)
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.post(BASE, json=BODY).status_code == 201
            yield c, server


def upload(c, text="七天退货", rev=1, doc="doc_one", name="说明.md", kb=KB, **kwargs):
    return c.post(kb + "/documents", headers=headers(**kwargs),
                  data=dict(doc_id=doc, revision=f"rev#{rev}", doc_name=name), files={"file": (name, text)})


def wait(c, response, status="succeeded", ws="ws_a"):
    assert response.status_code == 202, response.text
    for _ in range(1000):
        job = c.get(JOBS + response.json()["job_id"], headers=headers(ws)).json()
        if job["status"] in ("succeeded", "failed"):
            assert job["status"] == status and job["finished_at"], job
            return job
        time.sleep(.02)
    raise AssertionError("任务超时")


def chunks(c, **params):
    return c.get(DOC + "/chunks", params=params).json()["items"]


def test_a04():
    import pymupdf
    with sandbox() as (c, server):
        original = c.get(KB).json()
        preview = c.post(KB + "/preview", json={"text": "".join(f"# 标题{i}\n内容\n" for i in range(24))})
        assert preview.json()["truncated"] and len(preview.json()["items"]) == 20, preview.text
        assert not server.calls and c.get(KB).json() == original
        for name, content, code in (("a.txt", b"", 422), ("../a.txt", b"x", 422),
                                    ("a.exe", b"x", 415), ("a.txt", b"x" * 1048577, 413)):
            assert upload(c, content, name=name).status_code == code
        assert not c.app.state.service.db.query("SELECT * FROM jobs")
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Synthetic manual")
            pdf.set_toc([[1, "Manual", 1]])
            wait(c, upload(c, pdf.tobytes(), name="a.pdf"))
        item = chunks(c)[0]
        assert item["page"] == 1 and item["heading_path"] == "Manual"
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as f:
            f.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>示例文档</w:t></w:r></w:p></w:document>')
        wait(c, upload(c, out.getvalue(), 2, name="a.docx"))
        wait(c, upload(c, "文本测试", 3, name="a.txt"))
        wait(c, upload(c, "# 章节\n详情\n# 后记\n结束", 4, name="a.markdown"))
        assert chunks(c, page=2, page_size=1) == chunks(c)[1:]
        assert chunks(c)[0]["heading_path"] == "章节" and chunks(c)[0]["page"] is None


def test_a05():
    with sandbox() as (c, _):
        with ThreadPoolExecutor(4) as pool:
            jobs = list(pool.map(lambda i: upload(c, key="same"), range(4)))
        assert len({r.json()["job_id"] for r in jobs}) == 1
        job = wait(c, jobs[0])
        assert upload(c).json()["job_id"] == job["job_id"]
        assert upload(c, "不同").status_code == 409
        wait(c, upload(c, "同名", doc="doc_two"))
        assert c.get(KB).json()["doc_count"] == 2
        hits = retrieve(c, kb_ids=["kb_manual"]).json()["chunks"]
        assert {x["doc_id"]: x["content"] for x in hits} == {"doc_one": "七天退货", "doc_two": "同名"}
        wait(c, upload(c, rev=10))
        assert upload(c, rev=9).status_code == 409
        assert c.get(DOC, params={"revision": "rev#1"}).json()["active_revision"] == "rev#10"
        assert c.get(JOBS + job["job_id"], headers=headers("ws_b")).status_code == 404


def test_a06_a07():
    with sandbox() as (c, _):
        wait(c, upload(c))
        old = chunks(c)
        text = "".join(f"# 第{i}条\n十四天退货\n" for i in range(70))
        from ragbase.vectorstores.chroma import ChromaStore
        real = ChromaStore.upsert
        def broken(store, ids, *args):
            if store.count():
                raise RuntimeError()
            real(store, ids, *args)
        with patch.object(ChromaStore, "upsert", broken):
            wait(c, upload(c, text, 2), "failed")
            assert c.get(DOC).json()["active_revision"] == "rev#1" and chunks(c) == old
        with patch("ragbase.internal.index.HybridRetriever", side_effect=RuntimeError):
            wait(c, upload(c, text, 2), "failed")
            assert chunks(c) == old
            hits = retrieve(c, kb_ids=["kb_manual"]).json()["chunks"]
            assert [(h["revision"], h["content"]) for h in hits] == [("rev#1", "七天退货")]
            wait(c, c.post(KB + "/rebuild", json={"chunk_size": 150}), "failed")
            assert c.get(KB).json()["chunk_size"] == 500
        wait(c, upload(c, text, 2))
        assert all("十四天" in x["content"] for x in chunks(c))
        hits = retrieve(c, kb_ids=["kb_manual"]).json()["chunks"]
        assert hits and all(h["revision"] == "rev#2" and "十四天" in h["content"] for h in hits)
        old = chunks(c)
        with paused_build():
            r = c.post(KB + "/rebuild", headers=headers(), json={"chunk_size": 150})
            assert chunks(c) == old
            assert retrieve(c, kb_ids=["kb_manual"]).json()["chunks"] == hits
        wait(c, r)
        assert chunks(c) != old and c.get(KB).json()["chunk_size"] == 150


@contextmanager
def paused_build():
    from ragbase.internal.index import Index
    real = Index.build
    gate = threading.Event()
    def blocked(*args, **kwargs):
        assert gate.wait(10)
        return real(*args, **kwargs)
    with patch.object(Index, "build", blocked):
        try:
            yield
        finally:
            gate.set()


def test_a08_a09():
    with sandbox(internal_queue=0) as (c, _):
        config = c.app.state.service.settings
        c.post(BASE, headers=headers(), json=dict(BODY, kb_id="kb_other"))
        with ThreadPoolExecutor(1) as pool:
            with paused_build():
                first = upload(c)
                assert upload(c, rev=2).status_code == 409
                assert upload(c, kb=BASE + "/kb_other").status_code == 429
                deletion = pool.submit(c.delete, DOC)
                for _ in range(100):
                    if c.get(DOC).status_code == 404:
                        break
                    time.sleep(.01)
                assert c.get(DOC).status_code == 404
            assert deletion.result().status_code == 200
            wait(c, first, "failed")
            assert upload(c).status_code == 409
            wait(c, upload(c, doc="doc_two"))
            with paused_build():
                rebuild = c.post(KB + "/rebuild", json={})
                deletion = pool.submit(c.delete, KB)
                for _ in range(100):
                    if c.get(KB).status_code == 404:
                        break
                    time.sleep(.01)
            assert deletion.result().status_code == 200
            wait(c, rebuild, "failed")
        assert not list(config.internal_root.glob("col_*"))



def test_a08_cleanup():
    with sandbox() as (c, _):
        wait(c, upload(c))
        wait(c, upload(c, "保留样例", doc="doc_two"))
        with patch("ragbase.internal.index.shutil.rmtree", side_effect=OSError()):
            failed = c.delete(DOC)
            assert failed.status_code == 503 and failed.headers["retry-after"]
        assert c.get(DOC + "/chunks").status_code == 404
        assert c.delete(DOC).json()["deleted"]
        assert c.delete(DOC).json()["deleted"]
        assert c.get(KB).json()["doc_count"] == 1
        assert c.get(KB + "/documents/doc_two/chunks").json()["items"][0]["content"] == "保留样例"


def test_a09_restart():
    import subprocess
    with tempfile.TemporaryDirectory() as root, stub() as server:
        config = settings(root, embedding_base_url=server.url, reranker_base_url=server.url)
        script = """
import os, sys, threading
from test_internal import TestClient, create_app, settings, headers, upload, BASE, BODY
from ragbase.internal.index import Index
started = threading.Event()
def halt(*args, **kwargs):
    started.set()
    threading.Event().wait()
Index.build = halt
with TestClient(create_app(settings(sys.argv[1])), headers=headers()) as c:
    assert c.post(BASE, json=BODY).status_code == 201
    result = upload(c, key="restart")
    assert result.status_code == 202 and started.wait(5)
    print(result.json()["job_id"], flush=True)
    os._exit(0)
"""
        proc = subprocess.run([sys.executable, "-c", script, root], timeout=40, capture_output=True,
                              text=True, cwd=Path(__file__).parent)
        assert proc.returncode == 0, proc.stderr
        job_id = proc.stdout.strip().splitlines()[-1]
        with TestClient(create_app(config), headers=headers()) as c:
            job = wait(c, upload(c, key="restart"), "failed")
            assert job["job_id"] == job_id and job["error_key"] == "INTERRUPTED"
            wait(c, upload(c))
            assert c.delete(DOC).status_code == 200
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.get(DOC).status_code == 404 and upload(c).status_code == 409
            assert c.get(KB).json()["chunk_count"] == 0



REQUEST = dict(workspace_id="ws_a", kb_ids=["kb_manual", "kb_faq"],
               query="标准版支持几天退货？", top_k=4, score_threshold=.65)


def retrieve(c, **changes):
    req = REQUEST | changes
    return c.post(BASE + "/retrieve", headers=headers(req["workspace_id"]), json=req)


def test_a02_a03_boundaries():
    with sandbox() as (c, server):
        a, b = headers(), headers("ws_b")
        assert c.post(BASE, headers=b, json=BODY).status_code == 201
        c.post(BASE, headers=headers("ws_b"), json=dict(BODY, kb_id="kb_faq"))
        wait(c, upload(c, "甲标记"))
        wait(c, upload(c, "乙标记", doc="doc_b", ws="ws_b"), ws="ws_b")
        for h, mark in ((a, "甲标记"), (b, "乙标记")):
            wait(c, c.post(KB + "/rebuild", headers=h, json={}), ws=h["X-Workspace-Id"])
            res = retrieve(c, workspace_id=h["X-Workspace-Id"], kb_ids=["kb_manual"])
            assert [r["content"] for r in res.json()["chunks"]] == [mark], res.text
        for path in (DOC, DOC + "/chunks"):
            assert c.get(path, headers=b).status_code == 404
        assert c.delete(DOC, headers=b).status_code == 404
        before = len(server.calls)
        assert retrieve(c).status_code == 404 and len(server.calls) == before
        assert c.delete(KB, headers=b).status_code == 200
        assert c.get(DOC, headers=a).status_code == 200


def test_a10_a11_a12():
    with sandbox(internal_timeout=1) as (c, server):
        c.post(BASE, headers=headers(), json=dict(BODY, kb_id="kb_faq"))
        assert retrieve(c).json()["reason"] == "NO_HITS"
        job = wait(c, upload(c, "# 退款\n七天退货\n# 说明\n低分"))
        assert job["usage"] == {"embedding_tokens": 6, "rerank_requests": 0}
        wait(c, upload(c, "十四天退货", kb=BASE + "/kb_faq"))
        server.score = lambda text: .1 if "低分" in text else .65
        r = c.post(BASE + "/retrieve", headers={"X-Trace-Id": "req_demo"}, json=REQUEST)
        result = r.json()
        assert r.headers["X-Trace-Id"] == "req_demo" and len(r.content) <= 4 << 20
        assert result["usage"] == {"embedding_tokens": 3, "rerank_requests": 1}
        assert [x["kb_id"] for x in result["chunks"]] == ["kb_faq", "kb_manual"]
        assert "candidates" not in result and result["score_type"] == "rerank"
        for x in result["chunks"]:
            assert all(isinstance(x[k], str) for k in ("doc_id", "doc_name", "revision", "content", "chunk_id"))
            assert x["score"] == .65 and x["revision"] == "rev#1"
        assert len(retrieve(c, top_k=1).json()["chunks"]) == 1
        low = retrieve(c, score_threshold=.7, debug=True).json()
        assert low["refused"] and low["reason"] == "BELOW_THRESHOLD" and low["chunks"] == []
        assert len(low["candidates"]) == 3
        for changes in (dict(kb_ids=["kb_manual"] * 2), dict(top_k=0), dict(score_threshold=2),
                        dict(query=" "), dict(debug="false"), dict(top_k=True)):
            assert retrieve(c, **changes).status_code == 422
        assert c.post(BASE + "/retrieve", json=REQUEST | {"workspace_id": "ws_b"}).status_code == 403
        assert c.post(BASE + "/retrieve", json={k:v for k,v in REQUEST.items() if k!="workspace_id"}).status_code == 422
        server.score = lambda text: 2
        assert retrieve(c).json()["error_key"] == "SCORE_UNAVAILABLE"
        server.delay = 1.3
        assert retrieve(c).status_code == 504
    with sandbox(reranker_provider="none") as (c, _):
        wait(c, upload(c))
        assert retrieve(c, kb_ids=["kb_manual"]).json()["error_key"] == "SCORE_UNAVAILABLE"
        r = retrieve(c, kb_ids=["kb_manual"], score_threshold=0).json()
        assert r["score_type"] == "rrf" and r["chunks"][0]["score"] > 0


def test_a12_response_limit():
    with sandbox() as (c, _):
        with patch.object(c.app.state.service, "describe", return_value={"name": "文" * 1500000}):
            r = c.get(KB)
            assert r.status_code == 413 and r.json()["error_key"] == "PAYLOAD_TOO_LARGE"



def test_a13_standalone():
    import importlib.util
    import sqlite3
    if importlib.util.find_spec("langchain") is None:
        print("跳过：test_a13_standalone（当前为组件版核心环境，未安装独立版 Agent 依赖）")
        return
    from ragbase.db import MIGRATIONS, migrate
    from ragbase.config import Settings
    from ragbase.api.app import create_app as standalone

    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "old.sqlite"
        conn = sqlite3.connect(path)
        migrate(conn, MIGRATIONS[:4])
        conn.execute("UPDATE knowledge_bases SET name='原有资料'")
        conn.commit()
        conn.close()
        config = Settings(_env_file=None, db_path=path, kb_root=Path(root) / "kbs")
        with sandbox() as (c, _):
            wait(c, upload(c))
            for _ in range(2):
                with TestClient(standalone(settings=config, pipeline_factory=lambda s: None)) as legacy:
                    assert legacy.get(BASE, headers=headers()).status_code == 404
                    assert "原有资料" in legacy.get("/knowledge-bases").text
                    for route in ("/knowledge-bases", "/documents", "/diagnose/reports"):
                        assert "kb_manual" not in legacy.get(route).text
                    assert legacy.post("/search", json={"query":"七天退货"}).status_code == 503
                    assert legacy.app.state.db.schema_version() == len(MIGRATIONS)


def test_a14_limits():
    with sandbox(internal_cache=1, internal_workers=2, internal_readers=1) as (c, server):
        consumed = []
        def body_stream():
            for i in range(64):
                consumed.append(i)
                yield b"x" * 65536
        r = c.post(KB + "/documents", content=body_stream(),
                   headers={"Content-Type": "multipart/form-data; boundary=zz"})
        assert r.status_code == 413, r.text
        assert c.post(BASE, headers=headers(), json=dict(BODY, kb_id="kb_faq")).status_code == 201
        with paused_build():
            a, b = upload(c), upload(c, kb=BASE + "/kb_faq")
            for _ in range(100):
                if len(c.app.state.service.db.query("SELECT 1 FROM jobs WHERE status='running'")) == 2:
                    break
                time.sleep(.01)
            else:
                raise AssertionError("跨库并发不生效")
        wait(c, a)
        wait(c, b)
        for _ in range(2):
            assert len(retrieve(c).json()["chunks"]) == 2
            assert len(c.app.state.service.index.cache) == 1
        assert not any(sys.modules.get(m) for m in ("torch", "sentence_transformers"))
        assert set(server.calls) == {"/embeddings", "/rerank"}
        server.delay = .3
        with ThreadPoolExecutor(1) as pool:
            before = len(server.calls)
            first = pool.submit(retrieve, c)
            for _ in range(100):
                if len(server.calls) > before:
                    break
                time.sleep(.01)
            assert retrieve(c).status_code == 429
            assert first.result().status_code == 200



def test_protocol_and_recovery():
    with sandbox() as (c, server):
        for bad in ("kb_", "kb_中文", "kb_" + "a" * 34):
            assert c.post(BASE, headers=headers(), json=dict(BODY, kb_id=bad)).status_code == 422
        assert c.post(BASE, headers={"Idempotency-Key": "bad key"}, json=BODY).status_code == 422
        assert c.get(KB, headers={"X-Trace-Id": TOKEN}).headers["X-Trace-Id"] != TOKEN
        assert c.post(BASE, headers=headers(), json=dict(BODY, kb_id="kb_" + "a" * 33)).status_code == 201
        wait(c, upload(c, key="accepted"))
        assert upload(c, rev=2, key="accepted").json()["error_key"] == "IDEMPOTENCY_CONFLICT"
        assert c.get(DOC, params={"revision":"rev#1"}).status_code == 200
        bad = wait(c, upload(c, b"invalid", rev=2, name="bad.pdf"), "failed")
        assert bad["error_key"] == "PARSE_FAILED"
        assert c.get(DOC).json()["active_revision"] == "rev#1"
        assert c.patch(KB, headers=headers(), json=dict(retrieval_mode="bm25")).status_code == 200
        assert retrieve(c, kb_ids=["kb_manual"], query="无关英文xyz").json()["reason"] == "NO_HITS"
        assert retrieve(c, kb_ids=["kb_manual"], query="七天退货").json()["chunks"][0]["revision"] == "rev#1"
        assert c.patch(KB, headers=headers(), json=dict(retrieval_mode="vector")).status_code == 200
        with patch("ragbase.internal.search.create_reranker", side_effect=RuntimeError("私有信息")):
            r = retrieve(c, kb_ids=["kb_manual"])
            assert r.status_code == 503 and "私有信息" not in r.text


def test_a08_inflight_read():
    with sandbox() as (c, server):
        wait(c, upload(c))
        server.delay = .25
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(retrieve, c, kb_ids=["kb_manual"], debug=True)
            for _ in range(100):
                if "/rerank" in server.calls:
                    break
                time.sleep(.01)
            assert "/rerank" in server.calls
            assert c.delete(DOC).status_code == 200
            r = pending.result()
            assert r.status_code == 409 and "chunks" not in r.json()
        assert retrieve(c, kb_ids=["kb_manual"]).json()["chunks"] == []
        assert not c.app.state.service.index.cache


def test_a09_queue():
    with sandbox(internal_queue=1) as (c, _):
        c.post(BASE, headers=headers(), json=dict(BODY, kb_id="kb_faq"))
        with paused_build():
            a = upload(c)
            b = upload(c, kb=BASE + "/kb_faq")
            assert b.json()["status"] == "pending"
        wait(c, a)
        wait(c, b)
        assert len(retrieve(c).json()["chunks"]) == 2


def test_a11_missing_usage():
    with sandbox() as (c, server):
        server.report = False
        job = wait(c, upload(c))
        assert job["usage"]["embedding_tokens"] is None
        assert retrieve(c, kb_ids=["kb_manual"]).json()["usage"]["embedding_tokens"] is None



def test_startup_index_check():
    with tempfile.TemporaryDirectory() as root, stub() as server:
        config = settings(root, embedding_base_url=server.url, reranker_base_url=server.url)
        with TestClient(create_app(config), headers=headers()) as c:
            c.post(BASE, json=BODY)
            wait(c, upload(c))
            assert c.get(KB, headers={"Origin":"https://browser.invalid"}).status_code == 403
        with TestClient(create_app(config), headers=headers()) as c:
            assert retrieve(c, kb_ids=["kb_manual"]).json()["chunks"][0]["content"] == "七天退货"
        next(Path(root).glob("col_*/gen_*/signature.json")).unlink()
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.get(KB).json()["status"] == "error"
            assert retrieve(c, kb_ids=["kb_manual"]).status_code == 503
            wait(c, c.post(KB + "/rebuild", json={}))
            assert c.get(KB).json()["status"] == "ready"
            assert retrieve(c, kb_ids=["kb_manual"]).json()["chunks"]


def test_a10_duplicate_candidates():
    from ragbase.retrieval.hybrid import HybridRetriever
    with sandbox() as (c, _):
        wait(c, upload(c))
        original = HybridRetriever.invoke
        with patch.object(HybridRetriever, "invoke", lambda *a, **kw: original(*a, **kw) * 2):
            result = retrieve(c, kb_ids=["kb_manual"], debug=True).json()
            assert len(result["chunks"]) == len(result["candidates"]) == 1



def test_a11_failed_provider_usage():
    import httpx
    with sandbox() as (c, _):
        with patch.object(c.app.state.service.index.embeddings._client._client, "post",
                          side_effect=httpx.ReadTimeout("上游超时")):
            job = wait(c, upload(c), "failed")
        assert job["error_key"] == "PROVIDER_UNAVAILABLE"
        assert job["usage"]["embedding_tokens"] is None, job


@contextmanager
def invalid_delete_volume(change_model=False):
    with tempfile.TemporaryDirectory() as root, stub() as server:
        config = settings(root, embedding_base_url=server.url, reranker_base_url=server.url)
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.post(BASE, json=BODY).status_code == 201
            wait(c, upload(c, "待删除内容"))
            wait(c, upload(c, "历史文本", doc="doc_keep"))
            wait(c, upload(c, "# 售后规则\n保留政策", rev=2, doc="doc_keep", name="手册.md"))
        if change_model:
            config = config.model_copy(update={"embedding_model": "replacement-model"})
        else:
            next(Path(root).glob("col_*/gen_*/signature.json")).unlink()
        yield config


def assert_survivor(c):
    kb = c.get(KB).json()
    assert (kb["status"], kb["doc_count"], kb["chunk_count"]) == ("ready", 1, 1), kb
    assert c.get(DOC).status_code == c.get(DOC + "/chunks").status_code == 404
    assert upload(c, rev=3).status_code == 409
    path = KB + "/documents/doc_keep"
    assert c.get(path).json()["active_revision"] == "rev#2"
    result = retrieve(c, kb_ids=["kb_manual"], query="保留政策", debug=True).json()
    items = c.get(path + "/chunks").json()["items"]
    assert len(items) == len(result["chunks"]) == len(result["candidates"]) == 1
    for hit in [items[0], result["chunks"][0], result["candidates"][0]]:
        assert hit["chunk_id"] == items[0]["chunk_id"]
        assert (hit["kb_id"], hit["doc_id"], hit["doc_name"]) == ("kb_manual", "doc_keep", "手册.md")
        assert (hit["revision"], hit["heading_path"], hit["content"]) == ("rev#2", "售后规则", "# 售后规则\n保留政策")


def delete_and_reopen(change_model):
    with invalid_delete_volume(change_model) as config:
        key = headers(key="remove-one")
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.get(KB).json()["status"] == "error"
            response = c.delete(DOC, headers=key)
            assert response.status_code == 200, response.text
            assert_survivor(c)
            assert len(list(config.internal_root.glob("col_*/gen_*"))) == 1
            assert len(list(config.internal_root.glob("col_*/job_*"))) == 1
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.delete(DOC, headers=key).json() == {"deleted": True}
            assert_survivor(c)
            wait(c, c.post(KB + "/rebuild", json={}))
            assert_survivor(c)
            assert c.delete(KB).json()["deleted"]


def test_invalid_delete_changed_model():
    delete_and_reopen(True)


def test_invalid_delete_missing_signature():
    delete_and_reopen(False)


def test_invalid_delete_live_signature():
    with sandbox() as (c, _):
        wait(c, upload(c))
        wait(c, upload(c, "# 售后规则\n保留政策", rev=2, doc="doc_keep", name="手册.md"))
        service = c.app.state.service
        row = service.library("ws_a", "kb_manual")
        (service.root / row["physical"] / row["generation"] / "signature.json").unlink()
        response = c.delete(DOC)
        assert response.status_code == 200, response.text
        assert_survivor(c)
        assert len(list(service.root.glob("col_*/gen_*"))) == 1


def test_invalid_delete_retry():
    with invalid_delete_volume() as config:
        key = headers(key="recover")
        with TestClient(create_app(config), headers=headers()) as c:
            original = set(config.internal_root.glob("col_*/gen_*"))
            with patch.object(c.app.state.service.index, "snapshot", side_effect=RuntimeError):
                for _ in range(3):
                    response = c.delete(DOC, headers=key)
                    assert response.status_code == 503 and response.json()["error_key"] == "CLEANUP_FAILED"
                    assert c.get(DOC).status_code == 404
                    assert set(config.internal_root.glob("col_*/gen_*")) == original, "失败后遗留临时索引"
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.get(DOC).status_code == 404
            assert c.delete(DOC, headers=key).json() == {"deleted": True}
            assert_survivor(c)


def test_invalid_delete_whole_library():
    with invalid_delete_volume(True) as config:
        with TestClient(create_app(config), headers=headers()) as c:
            with patch.object(c.app.state.service.index, "add", side_effect=RuntimeError):
                assert c.delete(DOC).status_code == 503
        key = headers(key="remove-all")
        with TestClient(create_app(config), headers=headers()) as c:
            result = c.delete(KB, headers=key)
            assert result.status_code == 200, result.text
            assert not list(config.internal_root.glob("col_*"))
        with TestClient(create_app(config), headers=headers()) as c:
            assert c.delete(KB, headers=key).json() == {"deleted": True}
            assert c.get(KB).status_code == 404


if __name__ == "__main__":
    tests = [fn for name, fn in globals().items() if name.startswith("test_")]
    for fn in tests:
        fn()
        print("通过：" + fn.__name__)
    print(f"共 {len(tests)} 项测试通过")
