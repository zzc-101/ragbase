"""系统级对话模型配置（SQLite llm_models 表）的存储、校验与脱敏辅助。"""
from __future__ import annotations

import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import SecretStr

from ragbase.config import LLMConfig, Settings
from ragbase.db.core import Database

ENV_MODEL_ID = "env"
SUPPORTED_LLM_PROTOCOLS = ("openai",)


class LLMModelValidationError(ValueError):
    """对话模型配置参数不合法（HTTP 400）。"""


class LLMModelNotFoundError(KeyError):
    """对话模型不存在（HTTP 404）。"""

    def __init__(self, model_id: str):
        super().__init__(f"未找到对话模型：{model_id}")
        self.model_id = model_id


class LLMModelConflictError(RuntimeError):
    """对话模型名称冲突（HTTP 409）。"""


def mask_api_key(key: str | None) -> str:
    """返回脱敏后的密钥提示，绝不暴露完整密钥。"""
    raw = (key or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "***"
    return f"{raw[:3]}***{raw[-4:]}"


@dataclass(frozen=True)
class LLMModelRecord:
    id: str
    name: str
    protocol: str
    base_url: str
    api_key: str
    model: str
    temperature: float | None
    max_tokens: int | None
    timeout: float | None
    is_default: bool
    created_at: str
    updated_at: str

    def to_llm_config(self, base: Settings) -> LLMConfig:
        return LLMConfig(
            protocol=self.protocol,  # type: ignore[arg-type]
            base_url=self.base_url,
            api_key=SecretStr(self.api_key) if self.api_key else None,
            model=self.model,
            temperature=self.temperature if self.temperature is not None else base.llm_temperature,
            max_tokens=self.max_tokens if self.max_tokens is not None else base.llm_max_tokens,
            timeout=self.timeout if self.timeout is not None else base.llm_timeout,
            max_retries=base.llm_max_retries,
        )

    @property
    def api_key_hint(self) -> str:
        return mask_api_key(self.api_key)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_name(name: str) -> str:
    clean = (name or "").strip()
    if not clean or len(clean) > 64:
        raise LLMModelValidationError("模型名称不能为空且不超过 64 字")
    return clean


def _validate_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    if not clean or not clean.startswith(("http://", "https://")):
        raise LLMModelValidationError("Base URL 必须以 http:// 或 https:// 开头")
    if len(clean) > 500:
        raise LLMModelValidationError("Base URL 长度不能超过 500 字符")
    return clean


def _validate_model(model: str) -> str:
    clean = (model or "").strip()
    if not clean or len(clean) > 128:
        raise LLMModelValidationError("模型 ID 不能为空且不超过 128 字符")
    return clean


def _validate_api_key(api_key: str) -> str:
    clean = (api_key or "").strip()
    if not clean:
        raise LLMModelValidationError("API Key 不能为空（本地无鉴权服务如 Ollama 可填任意占位符，例如 ollama）")
    return clean


def _validate_protocol(protocol: str) -> str:
    clean = (protocol or "openai").strip().lower()
    if clean not in SUPPORTED_LLM_PROTOCOLS:
        raise LLMModelValidationError(f"暂不支持的协议：{protocol}（目前支持：{'、'.join(SUPPORTED_LLM_PROTOCOLS)}）")
    return clean


def _validate_temperature(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 2.0):
        raise LLMModelValidationError("temperature 必须在 0 ~ 2 之间")
    return float(value)


def _validate_max_tokens(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 128000):
        raise LLMModelValidationError("max_tokens 必须在 1 ~ 128000 之间")
    return value


def _validate_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (1.0 <= float(value) <= 600.0):
        raise LLMModelValidationError("timeout 必须在 1 ~ 600 秒之间")
    return float(value)


def _row_to_record(row: sqlite3.Row) -> LLMModelRecord:
    return LLMModelRecord(
        id=row["id"],
        name=row["name"],
        protocol=row["protocol"],
        base_url=row["base_url"],
        api_key=row["api_key"],
        model=row["model"],
        temperature=row["temperature"],
        max_tokens=row["max_tokens"],
        timeout=row["timeout"],
        is_default=bool(row["is_default"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class LLMModelStore:
    """llm_models 表的 CRUD 与默认模型管理。"""

    def __init__(self, db: Database):
        self._db = db

    def list(self) -> list[LLMModelRecord]:
        rows = self._db.query(
            "SELECT * FROM llm_models ORDER BY is_default DESC, created_at ASC, id ASC"
        )
        return [_row_to_record(row) for row in rows]

    def has_any(self) -> bool:
        rows = self._db.query("SELECT 1 FROM llm_models LIMIT 1")
        return bool(rows)

    def get(self, model_id: str) -> LLMModelRecord | None:
        rows = self._db.query("SELECT * FROM llm_models WHERE id = ?", (model_id,))
        return _row_to_record(rows[0]) if rows else None

    def require(self, model_id: str) -> LLMModelRecord:
        record = self.get(model_id)
        if record is None:
            raise LLMModelNotFoundError(model_id)
        return record

    def get_default(self) -> LLMModelRecord | None:
        rows = self._db.query("SELECT * FROM llm_models WHERE is_default = 1 LIMIT 1")
        return _row_to_record(rows[0]) if rows else None

    def create(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        protocol: str = "openai",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        is_default: bool = False,
    ) -> LLMModelRecord:
        clean_name = _validate_name(name)
        clean_url = _validate_url(base_url)
        clean_key = _validate_api_key(api_key)
        clean_model = _validate_model(model)
        clean_protocol = _validate_protocol(protocol)
        clean_temp = _validate_temperature(temperature)
        clean_max_tokens = _validate_max_tokens(max_tokens)
        clean_timeout = _validate_timeout(timeout)
        model_id = f"llm-{secrets.token_hex(4)}"
        now = _now_iso()
        try:
            with self._db.transaction() as conn:
                if is_default:
                    conn.execute("UPDATE llm_models SET is_default = 0 WHERE is_default = 1")
                conn.execute(
                    "INSERT INTO llm_models "
                    "(id, name, protocol, base_url, api_key, model, temperature, max_tokens, timeout, is_default, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        model_id,
                        clean_name,
                        clean_protocol,
                        clean_url,
                        clean_key,
                        clean_model,
                        clean_temp,
                        clean_max_tokens,
                        clean_timeout,
                        1 if is_default else 0,
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise LLMModelConflictError(f"模型名称已存在：{clean_name}") from exc
        return self.require(model_id)

    def update(
        self,
        model_id: str,
        *,
        name: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        protocol: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        clear_temperature: bool = False,
        clear_max_tokens: bool = False,
        clear_timeout: bool = False,
        is_default: bool | None = None,
    ) -> LLMModelRecord:
        if model_id == ENV_MODEL_ID:
            raise LLMModelValidationError("环境变量默认模型不可在页面修改，请编辑 .env 或新建自定义模型")
        current = self.require(model_id)
        new_name = _validate_name(name) if name is not None else current.name
        new_url = _validate_url(base_url) if base_url is not None else current.base_url
        new_key = _validate_api_key(api_key) if (api_key is not None and api_key.strip()) else current.api_key
        new_model = _validate_model(model) if model is not None else current.model
        new_protocol = _validate_protocol(protocol) if protocol is not None else current.protocol
        new_temp = None if clear_temperature else (
            _validate_temperature(temperature) if temperature is not None else current.temperature
        )
        new_max_tokens = None if clear_max_tokens else (
            _validate_max_tokens(max_tokens) if max_tokens is not None else current.max_tokens
        )
        new_timeout = None if clear_timeout else (
            _validate_timeout(timeout) if timeout is not None else current.timeout
        )
        new_default = current.is_default if is_default is None else bool(is_default)
        now = _now_iso()
        try:
            with self._db.transaction() as conn:
                if new_default:
                    conn.execute("UPDATE llm_models SET is_default = 0 WHERE is_default = 1 AND id != ?", (model_id,))
                conn.execute(
                    "UPDATE llm_models SET name=?, protocol=?, base_url=?, api_key=?, model=?, "
                    "temperature=?, max_tokens=?, timeout=?, is_default=?, updated_at=? WHERE id=?",
                    (
                        new_name,
                        new_protocol,
                        new_url,
                        new_key,
                        new_model,
                        new_temp,
                        new_max_tokens,
                        new_timeout,
                        1 if new_default else 0,
                        now,
                        model_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise LLMModelConflictError(f"模型名称已存在：{new_name}") from exc
        return self.require(model_id)

    def set_default(self, model_id: str) -> None:
        """设置默认对话模型；传 'env' 表示清除库内默认标记、回退到 .env 配置。"""
        with self._db.transaction() as conn:
            if model_id == ENV_MODEL_ID:
                conn.execute("UPDATE llm_models SET is_default = 0 WHERE is_default = 1")
                return
            row = conn.execute("SELECT 1 FROM llm_models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise LLMModelNotFoundError(model_id)
            conn.execute("UPDATE llm_models SET is_default = 0 WHERE is_default = 1")
            conn.execute("UPDATE llm_models SET is_default = 1, updated_at = ? WHERE id = ?", (_now_iso(), model_id))

    def delete(self, model_id: str) -> bool:
        if model_id == ENV_MODEL_ID:
            raise LLMModelValidationError("环境变量默认模型不能删除")
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM llm_models WHERE id = ?", (model_id,))
            return cur.rowcount > 0
