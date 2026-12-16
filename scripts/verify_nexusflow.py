"""在临时卷上启动真实 HTTP 服务及回环模型桩，任何断言失败均非零退出。"""
import argparse
import json
import math
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx

from nexusflow_stub import stub

ROOT = Path(__file__).resolve().parents[1]
BASE = "/internal/v1/kb"
KB = BASE + "/kb_manual"
QUERY = "标准版支持几天退货？"
SECRET_TEXT = "SYNTHETIC_PRIVATE_CANARY"


@contextmanager
def engine(port, token, server):
    with tempfile.TemporaryDirectory() as work:
        env = dict(PATH=os.environ["PATH"], HOME=work, PYTHONPATH=str(ROOT / "src"),
                   HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                   RAG_HOME=work + "/home", RAG_INTERNAL_ROOT=work + "/volume",
                   RAG_INTERNAL_ENABLED="true", RAG_INTERNAL_TOKEN=token, RAG_PORT=str(port),
                   RAG_EMBEDDING_PROVIDER="openai", RAG_RERANKER_PROVIDER="api",
                   RAG_EMBEDDING_BASE_URL=server.url, RAG_RERANKER_BASE_URL=server.url,
                   RAG_INTERNAL_CACHE="1", RAG_INTERNAL_TIMEOUT="2", RAG_LLM_MAX_RETRIES="0")
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen([sys.executable, "-m", "ragbase.internal"], cwd=work, env=env,
                                       stdout=log, stderr=log)
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
                    for _ in range(400):
                        if process.poll() is not None:
                            raise RuntimeError("临时服务启动失败，请检查端口与依赖")
                        try:
                            if client.get("/health").status_code == 200:
                                break
                        except httpx.ConnectError:
                            pass
                        time.sleep(.05)
                    else:
                        raise RuntimeError("临时服务启动超时")
                    yield client
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.seek(0)
                output = log.read().decode(errors="replace")
                assert all(v not in output for v in (SECRET_TEXT, token, QUERY, work)), "服务日志泄漏"


class Client:
    def __init__(self, client, token):
        self.client = client
        self.token = token
        self.tokens = self.reranks = 0

    def call(self, method, path, ws="ws_a", **kwargs):
        headers = {"X-Internal-Token": self.token, "X-Workspace-Id": ws,
                   "X-Trace-Id": "req_demo", "Idempotency-Key": uuid4().hex}
        response = self.client.request(method, path, headers=headers, **kwargs)
        assert response.headers["X-Trace-Id"] == "req_demo"
        assert response.is_success and len(response.content) <= 4 << 20, response.text[:250]
        return response.json()

    def upload(self, kb, text, ws, revision=1):
        result = self.call("POST", kb + "/documents", ws, files={"file": ("规则.md", text)},
                           data=dict(doc_id="doc_policy", doc_name="规则.md", revision=f"rev#{revision}"))
        for _ in range(500):
            job = self.call("GET", "/internal/v1/jobs/" + result["job_id"], ws)
            assert job["status"] != "failed", job
            if job["status"] == "succeeded":
                self.tokens += job["usage"]["embedding_tokens"]
                assert job["usage"]["rerank_requests"] == 0
                return
            time.sleep(.02)
        raise RuntimeError("等待索引超时")

    def seed(self):
        start = time.monotonic()
        size = chunks = 0
        for ws, kb, text in (("ws_a", "kb_manual", "# 退货规则\n标准版支持七天退货。" + SECRET_TEXT),
                             ("ws_a", "kb_faq", "常见问题与售后渠道。"),
                             ("ws_b", "kb_manual", "独立空间乙的测试标记。")):
            self.call("POST", BASE, ws, json=dict(kb_id=kb, name="手册"))
            self.upload(BASE + "/" + kb, text, ws)
            size += len(text.encode())
            chunks += self.call("GET", BASE + "/" + kb, ws)["chunk_count"]
        return dict(documents=3, bytes=size, chunks=chunks, index_ms=round(1000 * (time.monotonic() - start)))

    def query(self, ws="ws_a", both=False):
        start = time.monotonic()
        result = self.call("POST", BASE + "/retrieve", ws, json=dict(
            workspace_id=ws, kb_ids=["kb_manual", "kb_faq"] if both else ["kb_manual"],
            query=QUERY, top_k=4, score_threshold=.65))
        assert isinstance(result["chunks"], list)
        for item in result["chunks"]:
            assert all(isinstance(item[k], str) for k in ("content", "doc_id", "doc_name", "revision"))
            assert type(item["score"]) in (float, int)
        return result, (time.monotonic() - start) * 1000

    def account(self, result):
        self.tokens += result["usage"]["embedding_tokens"]
        self.reranks += result["usage"]["rerank_requests"]
        return result["chunks"]

    def verify(self):
        report = self.seed()
        durations = []
        with ThreadPoolExecutor(2) as pool:
            for response, ms in pool.map(lambda _: self.query(both=True), range(30)):
                hits = self.account(response)
                assert len(hits) == 2 and any("七天" in x["content"] for x in hits)
                assert not any("空间乙" in x["content"] for x in hits)
                durations.append(ms)
        durations.sort()
        for q in (.50, .95):
            report[f"p{round(q * 100)}_ms"] = round(durations[math.ceil(q * len(durations)) - 1], 2)
        self.upload(KB, "标准版改为十四天退货。", "ws_a", 2)
        hits = self.account(self.query()[0])
        assert len(hits) == 1 and "十四天" in hits[0]["content"] and hits[0]["revision"] == "rev#2"
        assert self.call("DELETE", KB + "/documents/doc_policy")["deleted"]
        empty = self.query()[0]
        assert not self.account(empty) and empty["refused"] and empty["reason"] == "NO_HITS"
        assert self.call("DELETE", KB)["deleted"]
        assert "空间乙" in self.account(self.query("ws_b")[0])[0]["content"]
        return dict(**report, concurrency=2, queries=len(durations), errors=0)


def regression():
    """隔离旧脚本中默认取当前目录的行为，仅复制源码、文档和版本库自带的题集。"""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name in ("src/ragbase", "tests", "scripts", "docs"):
            directory = root / name
            directory.mkdir(parents=True)
            paths = (ROOT / name).rglob("*.py") if name == "src/ragbase" else (
                ROOT / name).glob("*.md" if name == "docs" else "*.py")
            for source in paths:
                target = root / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        for name in ("README.md", "CHANGELOG.md", ".env.example", "pyproject.toml",
                     "docs/nexusflow.env.example", "src/ragbase/resources/env.example", "src/ragbase/resources/data_readme.txt",
                     "src/ragbase/resources/bm25_userdict.txt"):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        (root / "eval_questions.json").write_bytes(subprocess.check_output(
            ["git", "show", "HEAD:eval_questions.json"], cwd=ROOT))
        env = dict(PATH=os.environ["PATH"], HOME=work, RAG_HOME=work, PYTHONPATH=str(root / "src"),
                   ANONYMIZED_TELEMETRY="False", HF_HUB_OFFLINE="1")
        subprocess.run([sys.executable, "tests/run_all.py"], cwd=root, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--regression", action="store_true", help="在临时副本运行全量测试")
    group.add_argument("--serve", action="store_true", help="保留临时服务，等待外部客户端")
    group.add_argument("--seed", action="store_true", help="向临时服务载入样例")
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args()
    if args.regression:
        return regression()
    token = os.environ["NEXUSFLOW_DEMO_TOKEN"] if args.serve or args.seed else uuid4().hex
    if args.seed:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False) as http:
            print(Client(http, token).seed())
        return
    if not args.serve:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            args.port = sock.getsockname()[1]
    with stub() as server, engine(args.port, token, server) as http:
        if args.serve:
            print(f"临时服务 http://127.0.0.1:{args.port} 已就绪，Ctrl+C 退出", flush=True)
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass
            return
        client = Client(http, token)
        report = client.verify()
        assert set(server.calls) == {"/embeddings", "/rerank"}
        assert client.tokens == server.tokens and client.reranks == server.calls.count("/rerank")
        report.update(embedding_tokens=client.tokens, rerank_requests=client.reranks)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report["peak_rss_mib"] = round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
