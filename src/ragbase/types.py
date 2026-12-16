"""零外部依赖的核心数据类型：在未安装 langchain-core 的轻量组件版下提供兼容实现，
安装完整版（含 langchain-core）时自动复用原生类型，确保与 Agent / Ragas 无缝兼容。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from langchain_core.documents import Document
except ImportError:

    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: dict[str, Any] = field(default_factory=dict)


try:
    from langchain_core.embeddings import Embeddings as EmbeddingsBase
except ImportError:

    class EmbeddingsBase:  # type: ignore[no-redef]
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise NotImplementedError

        def embed_query(self, text: str) -> list[float]:
            raise NotImplementedError
