"""文档清洗层：规范文本，并过滤重复页眉页脚和空页面。"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from langchain_core.documents import Document


CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HORIZONTAL_WHITESPACE = re.compile(r"[ \t\u00a0\u3000]+")
MULTIPLE_BLANK_LINES = re.compile(r"\n{3,}")
_MD_TABLE_SEP = re.compile(r"^\|?[\s:\-|]+\|?$")
_CODE_FENCE = re.compile(r"^\s*```")


@dataclass
class CleaningReport:
    input_documents: int = 0
    output_documents: int = 0
    empty_documents_removed: int = 0
    repeated_boilerplate_lines_removed: int = 0
    repeated_boilerplate_patterns: int = 0


def normalize_line(line: str) -> str:
    line = unicodedata.normalize("NFKC", line)
    line = CONTROL_CHARACTERS.sub("", line)
    return HORIZONTAL_WHITESPACE.sub(" ", line).strip()


def _normalize_code_line(line: str) -> str:
    """代码块内保留前导缩进，仅清理控制字符和行尾空白。"""
    return CONTROL_CHARACTERS.sub("", line).rstrip()


def _is_structural_line(line: str) -> bool:
    """Markdown 表格分隔行、代码围栏行属于结构语法，不应被当作重复页眉页脚剔除。"""
    stripped = line.strip()
    if not stripped:
        return False
    if _CODE_FENCE.match(stripped):
        return True
    if "|" in stripped and "-" in stripped and _MD_TABLE_SEP.fullmatch(stripped):
        return True
    return False


def normalize_text(text: str) -> str:
    """规范 Unicode、控制字符、横向空白和连续空行；围栏代码块内部保留缩进。"""
    result: list[str] = []
    in_code = False
    for raw_line in text.splitlines():
        if _CODE_FENCE.match(raw_line):
            in_code = not in_code
            result.append(normalize_line(raw_line))
        elif in_code:
            result.append(_normalize_code_line(raw_line))
        else:
            result.append(normalize_line(raw_line))
    return MULTIPLE_BLANK_LINES.sub("\n\n", "\n".join(result)).strip()


def line_key(line: str) -> str:
    return re.sub(r"\s+", "", normalize_line(line)).lower()


def find_repeated_boilerplate_lines(documents: list[Document]) -> set[str]:
    """识别跨大量页面重复的短模板行，如页眉、页脚和书名。"""
    if len(documents) < 3:
        return set()

    occurrences = Counter()
    for document in documents:
        lines = [line for line in document.page_content.splitlines() if line.strip() and not _is_structural_line(line)]
        occurrences.update({line_key(line) for line in lines if line_key(line)})

    threshold = max(3, math.ceil(len(documents) * 0.3))
    return {
        key
        for key, count in occurrences.items()
        if count >= threshold and 4 <= len(key) <= 80
    }


def clean_documents(
    documents: list[Document],
) -> tuple[list[Document], CleaningReport]:
    """按文档集合清洗内容，同时返回可观测的清洗报告。"""
    report = CleaningReport(input_documents=len(documents))
    repeated_lines = find_repeated_boilerplate_lines(documents)
    report.repeated_boilerplate_patterns = len(repeated_lines)
    cleaned_documents = []

    for document in documents:
        raw_lines = document.page_content.splitlines()
        kept_lines = []
        in_code = False
        for line in raw_lines:
            if _CODE_FENCE.match(line):
                in_code = not in_code
                kept_lines.append(line)
                continue
            if not in_code and not _is_structural_line(line) and line_key(line) in repeated_lines:
                report.repeated_boilerplate_lines_removed += 1
                continue
            kept_lines.append(line)

        content = normalize_text("\n".join(kept_lines))
        if not content:
            report.empty_documents_removed += 1
            continue

        metadata = dict(document.metadata)
        metadata["cleaned"] = True
        cleaned_documents.append(Document(page_content=content, metadata=metadata))

    report.output_documents = len(cleaned_documents)
    return cleaned_documents, report
