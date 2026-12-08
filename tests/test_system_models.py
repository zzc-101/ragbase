"""系统配置页与多对话模型切换（迁移 6、CRUD、密钥脱敏、默认切换、对话按 model_id 路由、鉴权）单元测试。"""
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from ragbase.api import app as api_module
from ragbase.api.app import create_app
from ragbase.config import Settings
from ragbase.retrieval.hybrid import HybridRetriever
from ragbase.retrieval.pipeline import RAGPipeline
from ragbase.vectorstores.base import Hit, Record


class _MemStore:
    def __init__(self):
        self.name = "mem"
        self._records: dict[str, Record] = {
            "f_0": Record(id="f_0", text="测试片段内容", metadata={"source": "doc.md", "fid": "f", "chunk_index": 0}, vector=[1.0, 0.0]),
        }

    def count(self) -> int:
        return len(self._records)

    def iter_all(self, with_vectors: bool = False):
        return iter(self._records.values())

    def query(self, query_vector, k: int, sources=None):
        return [Hit(id=r.id, text=r.text, metadata=r.metadata, score=0.1) for r in list(self._records.values())[:k]]

    def close(self) -> None:
        pass


class _FakeEmb:
    def embed_query(self, text: str):
        return [1.0, 0.0]


class _FakeRerank:
    def rerank_with_scores(self, query: str, docs: list[str], top_k: int):
        return [(i, 0.95) for i in range(min(top_k, len(docs)))]


class _StubChat:
    def __init__(self, model_id: str):
        self.model_id = model_id

    def chat(self, session_id: str, message: str, sources=None):
        from dataclasses import dataclass

        @dataclass
        class _Res:
            session_id: str
            answer: str
            citations: list
            tool_calls: list

        return _Res(session_id, f"reply from {self.model_id}", [], [])

    def close(self) -> None:
        pass


def test_system_config_and_multi_model_lifecycle():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = _MemStore()
        seen_models: list[str | None] = []

        def pipe_factory(cfg: Settings) -> RAGPipeline:
            retriever = HybridRetriever(store, _FakeEmb(), mode="hybrid", build_bm25=True, cache_dir=cfg.cache_dir)
            return RAGPipeline(retriever=retriever, reranker=_FakeRerank(), answer_chain=None, embeddings=_FakeEmb(), device="cpu")

        def chat_factory(pipeline, cfg, model_id=None, **_kwargs):
            seen_models.append(model_id)
            return _StubChat(model_id or "env")

        settings = Settings(
            _env_file=None,
            db_path=root / "ragbase.db",
            kb_root=root / "kbs",
            data_dir=root / "data",
            db_dir=root / "chroma_db",
            meta_file=root / ".ingest_meta.json",
            cache_dir=root / ".bm25_cache",
            llm_base_url="https://api.example.com/v1",
            llm_api_key="sk-env-secret-9999",
            llm_model="env-default-model",
        )
        app = create_app(settings=settings, pipeline_factory=pipe_factory, chat_factory=chat_factory)
        orig_count = api_module.collection_count
        api_module.collection_count = lambda _cfg: store.count()
        try:
            with TestClient(app) as client:
                # 1. 初始系统配置包含环境变量默认项，且不泄露明文密钥
                cfg = client.get("/system/config")
                assert cfg.status_code == 200, cfg.text
                cdata = cfg.json()
                assert "sk-env-secret-9999" not in cfg.text
                assert cdata["active_default_model_id"] == "env"
                assert len(cdata["llm_models"]) == 1
                assert cdata["llm_models"][0]["id"] == "env"
                assert cdata["llm_models"][0]["is_default"] is True
                assert cdata["llm_models"][0]["api_key_hint"] == "sk-***9999"

                # 2. 新增两个自定义模型，并将第二个设为默认
                c1 = client.post(
                    "/llm-models",
                    json={
                        "name": "DeepSeek Chat",
                        "base_url": "https://api.deepseek.com/v1",
                        "api_key": "sk-ds-secret-1234",
                        "model": "deepseek-chat",
                    },
                )
                assert c1.status_code == 201, c1.text
                m1 = c1.json()
                assert "sk-ds-secret-1234" not in c1.text
                assert m1["api_key_hint"] == "sk-***1234"
                assert m1["is_default"] is False

                c2 = client.post(
                    "/llm-models",
                    json={
                        "name": "Doubao Thinking",
                        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                        "api_key": "ak-volc-secret-5678",
                        "model": "doubao-seed-thinking",
                        "temperature": 0.3,
                        "is_default": True,
                    },
                )
                assert c2.status_code == 201, c2.text
                m2 = c2.json()
                assert m2["is_default"] is True

                # 3. 列表接口应以 m2 为默认
                listed = client.get("/llm-models").json()
                assert listed["active_default_id"] == m2["id"]
                assert len(listed["items"]) == 3

                # 4. PATCH 留空 api_key 应保留原密钥
                upd = client.patch(f"/llm-models/{m1['id']}", json={"name": "DeepSeek V3", "api_key": ""})
                assert upd.status_code == 200, upd.text
                assert upd.json()["name"] == "DeepSeek V3"
                assert upd.json()["api_key_hint"] == "sk-***1234"

                # 5. 对话按 model_id 切换（默认 m2 / 显式指定 m1 / 显式指定 env / 不存在 -> 404）
                r_def = client.post("/chat", json={"message": "hello"})
                assert r_def.status_code == 200 and m2["id"] in r_def.json()["answer"]

                r_m1 = client.post("/chat", json={"message": "hello", "model_id": m1["id"]})
                assert r_m1.status_code == 200 and m1["id"] in r_m1.json()["answer"]

                r_env = client.post("/chat", json={"message": "hello", "model_id": "env"})
                assert r_env.status_code == 200 and "env" in r_env.json()["answer"]

                assert client.post("/chat", json={"message": "hello", "model_id": "llm-nope"}).status_code == 404

                # 6. 切换默认回 env，再删除自定义模型（env 不可删除 -> 400）
                back = client.post("/llm-models/env/default")
                assert back.status_code == 200 and back.json()["active_default_id"] == "env"
                assert client.delete("/llm-models/env").status_code == 400
                assert client.delete(f"/llm-models/{m1['id']}").status_code == 200
                assert client.delete(f"/llm-models/{m1['id']}").status_code == 404
        finally:
            api_module.collection_count = orig_count


def test_system_config_requires_api_key_when_auth_enabled():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            _env_file=None,
            db_path=root / "ragbase.db",
            kb_root=root / "kbs",
            api_key="top-secret-key",
        )
        app = create_app(settings=settings)
        with TestClient(app) as client:
            # /settings SPA 页面放行
            assert client.get("/settings").status_code == 200
            # 系统配置和模型 API 默认拒绝
            assert client.get("/system/config").status_code == 401
            assert client.get("/llm-models").status_code == 401
            assert client.post("/llm-models", json={}).status_code == 401
            # 带密钥通过
            headers = {"Authorization": "Bearer top-secret-key"}
            assert client.get("/system/config", headers=headers).status_code == 200
            assert client.get("/llm-models", headers=headers).status_code == 200


if __name__ == "__main__":
    test_system_config_and_multi_model_lifecycle()
    test_system_config_requires_api_key_when_auth_enabled()
    print("共 2 项测试通过")
