"""文档切分层：结构感知切分（保护 Markdown 表格与围栏代码块、提取 Markdown 章节路径）并做片段级去重。"""
import re
import unicodedata
from dataclasses import dataclass

from ragbase.types import Document


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "，", " ", "")

_CODE_FENCE_RE = re.compile(r"^\s*```([^\n`]*)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")


@dataclass
class SplittingReport:
    input_documents: int = 0
    raw_chunks: int = 0
    output_chunks: int = 0
    empty_chunks_removed: int = 0
    duplicate_chunks_removed: int = 0


class RecursiveCharacterTextSplitter:
    """零依赖递归字符切分器（兼容 LangChain RecursiveCharacterTextSplitter 语义）。"""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: list[str] | tuple[str, ...] = DEFAULT_SEPARATORS,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = list(separators)

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        sep_len = len(separator)
        docs: list[str] = []
        current: list[str] = []
        total = 0
        for piece in splits:
            piece_len = len(piece)
            if current and total + piece_len + sep_len > self._chunk_size:
                merged = separator.join(current).strip()
                if merged:
                    docs.append(merged)
                while total > self._chunk_overlap or (
                    current and total + piece_len + sep_len > self._chunk_size and total > 0
                ):
                    removed = current.pop(0)
                    total -= len(removed) + (sep_len if current else 0)
            if current:
                total += sep_len
            current.append(piece)
            total += piece_len
        if current:
            merged = separator.join(current).strip()
            if merged:
                docs.append(merged)
        return docs

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self._chunk_size:
            stripped = text.strip()
            return [stripped] if stripped else []

        separator = separators[-1]
        next_separators: list[str] = []
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator = candidate
                next_separators = separators[idx + 1 :]
                break

        splits = [s for s in (list(text) if separator == "" else text.split(separator)) if s]
        final_chunks: list[str] = []
        good_splits: list[str] = []
        for piece in splits:
            if len(piece) <= self._chunk_size:
                good_splits.append(piece)
            else:
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, separator))
                    good_splits = []
                if not next_separators:
                    final_chunks.append(piece)
                else:
                    final_chunks.extend(self._split_text(piece, next_separators))
        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, separator))
        return final_chunks

    def split_text(self, text: str) -> list[str]:
        return self._split_text(text, self._separators)

    def split_documents(self, documents: list[Document]) -> list[Document]:
        result: list[Document] = []
        for doc in documents:
            for piece in self.split_text(doc.page_content):
                result.append(Document(page_content=piece, metadata=dict(doc.metadata)))
        return result


def create_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """创建中文友好的递归字符切分器。"""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=list(DEFAULT_SEPARATORS),
    )


def normalized_chunk_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", "", text)


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and "|" in stripped


def _segment_blocks(text: str) -> list[tuple[str, str]]:
    """把文档拆成有序的 (kind, content) 块：kind 为 'text' | 'code' | 'table'。"""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    text_buf: list[str] = []
    i = 0
    total = len(lines)

    def flush_text() -> None:
        if text_buf:
            chunk = "\n".join(text_buf).strip()
            if chunk:
                blocks.append(("text", chunk))
            text_buf.clear()

    while i < total:
        line = lines[i]
        # 1. 围栏代码块 ```...```
        if _CODE_FENCE_RE.match(line):
            flush_text()
            code_lines = [line]
            i += 1
            while i < total:
                code_lines.append(lines[i])
                if _CODE_FENCE_RE.match(lines[i]):
                    i += 1
                    break
                i += 1
            blocks.append(("code", "\n".join(code_lines).strip()))
            continue

        # 2. Markdown 表格（表头行 + 分隔行 + 至少 0 行数据行）
        if i + 1 < total and _is_table_row(line) and _TABLE_SEP_RE.match(lines[i + 1]):
            flush_text()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < total and _is_table_row(lines[i]) and not _CODE_FENCE_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("table", "\n".join(table_lines).strip()))
            continue

        text_buf.append(line)
        i += 1

    flush_text()
    return blocks


def _split_table_block(table_text: str, chunk_size: int) -> list[str]:
    """切分超大 Markdown 表格：按行分片，每个后续片段都重复保留表头与分隔行。"""
    if len(table_text) <= chunk_size:
        return [table_text]
    lines = table_text.splitlines()
    if len(lines) <= 2:
        return [table_text]
    header_prefix = "\n".join(lines[:2])
    body_rows = lines[2:]
    pieces: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_prefix)

    for row in body_rows:
        added = 1 + len(row)
        if current_rows and current_len + added > chunk_size:
            pieces.append("\n".join([header_prefix, *current_rows]))
            current_rows = [row]
            current_len = len(header_prefix) + added
        else:
            current_rows.append(row)
            current_len += added

    if current_rows:
        pieces.append("\n".join([header_prefix, *current_rows]))
    return pieces or [table_text]


def _split_code_block(code_text: str, chunk_size: int) -> list[str]:
    """切分超大围栏代码块：按行边界分片，并在每个分片保留围栏标记。"""
    if len(code_text) <= chunk_size:
        return [code_text]
    lines = code_text.splitlines()
    if len(lines) <= 2:
        return [code_text]
    open_fence = lines[0]
    has_close = bool(_CODE_FENCE_RE.match(lines[-1]))
    close_fence = lines[-1] if has_close else "```"
    body = lines[1:-1] if has_close else lines[1:]
    overhead = len(open_fence) + len(close_fence) + 2

    pieces: list[str] = []
    current: list[str] = []
    current_len = overhead

    for line in body:
        added = len(line) + 1
        if current and current_len + added > chunk_size:
            pieces.append("\n".join([open_fence, *current, close_fence]))
            current = [line]
            current_len = overhead + added
        else:
            current.append(line)
            current_len += added

    if current:
        pieces.append("\n".join([open_fence, *current, close_fence]))
    return pieces or [code_text]


def _update_heading_stack(stack: list[tuple[int, str]], text: str) -> str | None:
    """扫描普通文本块中的 Markdown 标题（# ~ ####），更新标题栈并返回当前生效的章节路径。"""
    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line.strip())
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        if not title:
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    if not stack:
        return None
    return " > ".join(title for _, title in stack)


def _split_single_document(
    document: Document,
    splitter: RecursiveCharacterTextSplitter,
    chunk_size: int,
    heading_stack: list[tuple[int, str]],
    extract_md_headings: bool,
) -> list[Document]:
    blocks = _segment_blocks(document.page_content)
    if not blocks:
        return []

    # 纯普通文本且无须 Markdown 章节提取时，直接沿用原切分路径（零额外开销）
    has_special = any(kind != "text" for kind, _ in blocks)
    if not has_special and not extract_md_headings:
        return splitter.split_documents([document])

    raw_pieces: list[tuple[str, str | None]] = []  # (content, heading_path_override)
    for kind, content in blocks:
        if kind == "text":
            # 若需要提取 Markdown 章节，先按标题行拆段，确保每段拿到准确章节路径
            if extract_md_headings:
                sub_buf: list[str] = []
                for line in content.splitlines():
                    if _MD_HEADING_RE.match(line.strip()) and sub_buf:
                        segment = "\n".join(sub_buf).strip()
                        if segment:
                            cur_heading = " > ".join(t for _, t in heading_stack) if heading_stack else None
                            for piece in splitter.split_text(segment):
                                raw_pieces.append((piece, cur_heading))
                        sub_buf.clear()
                    _update_heading_stack(heading_stack, line)
                    sub_buf.append(line)
                if sub_buf:
                    segment = "\n".join(sub_buf).strip()
                    if segment:
                        cur_heading = " > ".join(t for _, t in heading_stack) if heading_stack else None
                        for piece in splitter.split_text(segment):
                            raw_pieces.append((piece, cur_heading))
            else:
                for piece in splitter.split_text(content):
                    raw_pieces.append((piece, None))
        elif kind == "table":
            cur_heading = " > ".join(t for _, t in heading_stack) if (extract_md_headings and heading_stack) else None
            for piece in _split_table_block(content, chunk_size):
                raw_pieces.append((piece, cur_heading))
        else:  # code
            cur_heading = " > ".join(t for _, t in heading_stack) if (extract_md_headings and heading_stack) else None
            for piece in _split_code_block(content, chunk_size):
                raw_pieces.append((piece, cur_heading))

    # 合并相邻的短片段（同一章节路径下，且合并后不超过 chunk_size，避免表格/代码块前出现过碎的标题行）
    merged: list[tuple[str, str | None]] = []
    for piece, heading in raw_pieces:
        if (
            merged
            and merged[-1][1] == heading
            and len(merged[-1][0]) + 2 + len(piece) <= chunk_size
        ):
            merged[-1] = (f"{merged[-1][0]}\n\n{piece}", heading)
        else:
            merged.append((piece, heading))

    result: list[Document] = []
    for piece, heading in merged:
        meta = dict(document.metadata)
        if heading and not meta.get("heading_path"):
            meta["heading_path"] = heading
        result.append(Document(page_content=piece, metadata=meta))
    return result


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], SplittingReport]:
    """结构感知切分（保护表格与代码块）并删除文件内部的空片段和完全重复片段。"""
    report = SplittingReport(input_documents=len(documents))
    splitter = create_splitter(chunk_size, chunk_overlap)
    heading_stack: list[tuple[int, str]] = []

    chunks: list[Document] = []
    for doc in documents:
        source = str(doc.metadata.get("source") or "").lower()
        extract_md = source.endswith((".md", ".markdown"))
        chunks.extend(_split_single_document(doc, splitter, chunk_size, heading_stack, extract_md))
    report.raw_chunks = len(chunks)

    unique_chunks = []
    seen = set()
    for chunk in chunks:
        key = normalized_chunk_key(chunk.page_content)
        if not key:
            report.empty_chunks_removed += 1
            continue
        if key in seen:
            report.duplicate_chunks_removed += 1
            continue
        seen.add(key)
        unique_chunks.append(chunk)

    report.output_chunks = len(unique_chunks)
    return unique_chunks, report
