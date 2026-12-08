"""多知识库的磁盘目录布局、每库 Settings 视图与旧单库布局的物理迁移。"""
import logging
from pathlib import Path

from ragbase.config import Settings
from ragbase.kbs.store import DEFAULT_KB_ID, KnowledgeBase

logger = logging.getLogger(__name__)

# 需要从旧根目录迁入 kbs/default/ 的文件/目录（源属性名 -> 目标相对路径）
_LEGACY_ITEMS: tuple[tuple[str, str], ...] = (
    ("data_dir", "data"),
    ("db_dir", "chroma_db"),
    ("qdrant_path", "qdrant_db"),
    ("meta_file", ".ingest_meta.json"),
    ("cache_dir", ".bm25_cache"),
)


class LayoutMigrationError(RuntimeError):
    """旧布局迁移到 kbs/default/ 失败（如源与目标同时存在，或自定义路径在主目录外）。"""


def kb_dir(settings: Settings, kb_id: str) -> Path:
    return settings.kb_root_dir() / kb_id


def _uses_explicit_legacy_paths(base: Settings) -> bool:
    """调用方显式指定了 data_dir / db_dir 且未指定 kb_root（例如旧版单元测试或自定义单库路径）。"""
    return "kb_root" not in base.model_fields_set and bool(
        {"data_dir", "db_dir", "meta_file"} & set(base.model_fields_set)
    )


def kb_settings(base: Settings, kb: KnowledgeBase) -> Settings:
    """构造指定知识库的 Settings 视图：路径全部指向 kbs/<kb.id>/，集合与阈值取库级配置。"""
    if kb.id == DEFAULT_KB_ID and _uses_explicit_legacy_paths(base):
        return base.model_copy(
            update={
                "collection": kb.collection,
                "min_score": kb.min_score if kb.min_score is not None else base.min_score,
                "context_min_score": (
                    kb.context_min_score if kb.context_min_score is not None else base.context_min_score
                ),
            }
        )
    home = kb_dir(base, kb.id)
    return base.model_copy(
        update={
            "data_dir": home / "data",
            "db_dir": home / "chroma_db",
            "qdrant_path": home / "qdrant_db",
            "meta_file": home / ".ingest_meta.json",
            "index_info_file": home / ".index_info.json",
            "cache_dir": home / ".bm25_cache",
            "collection": kb.collection,
            "min_score": kb.min_score if kb.min_score is not None else base.min_score,
            "context_min_score": (
                kb.context_min_score if kb.context_min_score is not None else base.context_min_score
            ),
        }
    )


def _is_nonempty_path(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.iterdir())
    return True


def ensure_kb_layout(settings: Settings) -> list[tuple[Path, Path]]:
    """确保多知识库目录结构就绪；若检测到旧单库布局（根目录存在 data/chroma_db 等），
    将其同盘 rename 迁入 <kb_root>/default/。返回本次实际移动的 (src, dst) 列表（幂等）。
    """
    if _uses_explicit_legacy_paths(settings):
        return []
    kb_root = settings.kb_root_dir()
    default_dir = kb_root / DEFAULT_KB_ID
    base_root = kb_root.parent.resolve()

    candidates: list[tuple[Path, Path]] = []
    for attr, rel in _LEGACY_ITEMS:
        src = Path(getattr(settings, attr)).resolve()
        dst = (default_dir / rel).resolve()
        if src == dst or not src.exists():
            continue
        # 仅当源路径位于主目录（kb_root 的父目录）下时自动迁移；外部自定义路径不擅自搬动
        if not src.is_relative_to(base_root):
            continue
        candidates.append((src, dst))

    # .index_info.json：跟在 meta_file 同目录
    idx_src = settings.index_info_path.resolve()
    idx_dst = (default_dir / ".index_info.json").resolve()
    if idx_src != idx_dst and idx_src.exists() and idx_src.is_relative_to(base_root):
        candidates.append((idx_src, idx_dst))

    if not candidates:
        (default_dir / "data").mkdir(parents=True, exist_ok=True)
        return []

    # 先整体检查冲突，避免搬了一半报错
    conflicts = [(src, dst) for src, dst in candidates if _is_nonempty_path(dst)]
    if conflicts:
        detail = "；".join(f"{src} -> {dst}" for src, dst in conflicts)
        raise LayoutMigrationError(
            f"检测到旧布局与新目录同时存在，无法自动迁移，请手动合并后重试：{detail}"
        )

    default_dir.mkdir(parents=True, exist_ok=True)
    moved: list[tuple[Path, Path]] = []
    for src, dst in candidates:
        if dst.exists() and dst.is_dir():
            dst.rmdir()  # 空目录可安全移除后再 rename
        src.rename(dst)
        moved.append((src, dst))
        logger.info("已迁移旧路径：%s -> %s", src, dst)

    (default_dir / "data").mkdir(parents=True, exist_ok=True)
    return moved
