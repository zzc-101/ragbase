"""冻结的内部请求格式。"""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

KBID = Annotated[str, Field(pattern=r"^kb_[A-Za-z0-9_-]{1,33}$")]
DOCID = Annotated[str, Field(pattern=r"^doc_[A-Za-z0-9_-]{1,32}$")]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
Mode = Literal["hybrid", "vector", "bm25"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Create(Body):
    kb_id: KBID
    name: Name
    description: str = Field("", max_length=4096)
    chunk_size: int = Field(500, ge=100, le=2000)
    chunk_overlap: int = Field(50, ge=0)
    retrieval_mode: Mode = "hybrid"


class Patch(Body):
    name: Name | None = None
    description: str | None = Field(None, max_length=4096)
    retrieval_mode: Mode | None = None


class Slicing(Body):
    chunk_size: int | None = Field(None, ge=100, le=2000)
    chunk_overlap: int | None = Field(None, ge=0)


class Preview(Slicing):
    text: str = Field(min_length=1)


class Upload(Body):
    doc_id: DOCID
    doc_name: str = Field(min_length=1, max_length=255)
    revision: str = Field(pattern=r"^rev#[1-9][0-9]*$")


class Retrieve(Body):
    workspace_id: str
    kb_ids: list[KBID] = Field(min_length=1, max_length=8)
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    top_k: int = Field(ge=1, le=20)
    score_threshold: float = Field(ge=0, le=1)
    debug: bool = False
