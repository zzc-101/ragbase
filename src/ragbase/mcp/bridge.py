"""MCP stdio 桥接：将本地 MCP 客户端（Claude Desktop / Cursor 等）的 stdin/stdout JSON-RPC
消息转发到运行中的 `ragbase serve` HTTP `/mcp` 端点。

优势：
- 启动极快（不导入 torch / chromadb / 向量库），复用运行中服务已加载的模型显存和 BM25 快照。
- stdout 严格只输出 JSON-RPC 2.0 响应行；所有诊断信息输出到 stderr。
"""
import json
import sys
from typing import TextIO

import httpx

PARSE_ERROR = -32700
TRANSPORT_ERROR = -32000


def _write_line(out: TextIO, payload: object) -> None:
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _error_payload(req_id: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def run_stdio_bridge(
    url: str,
    api_key: str | None = None,
    timeout: float = 60.0,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    client: httpx.Client | None = None,
) -> int:
    """逐行读取 stdin 的 JSON-RPC 消息并 POST 到 url，把响应写回 stdout。"""
    inp = stdin or sys.stdin
    out = stdout or sys.stdout
    err = stderr or sys.stderr

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                _write_line(out, _error_payload(None, PARSE_ERROR, f"JSON 解析失败：{exc}"))
                continue

            is_notification = isinstance(message, dict) and "id" not in message
            req_id = message.get("id") if isinstance(message, dict) else None

            try:
                response = http.post(url, json=message, headers=headers)
            except httpx.HTTPError as exc:
                hint = f"无法连接 ragbase 服务（{url}）：{exc}。请先运行 ragbase serve。"
                print(hint, file=err, flush=True)
                if not is_notification:
                    _write_line(out, _error_payload(req_id, TRANSPORT_ERROR, hint))
                continue

            if response.status_code == 202 or not response.content:
                continue

            if response.status_code >= 400:
                detail = response.text.strip()
                try:
                    parsed_err = response.json()
                    detail = parsed_err.get("detail") or parsed_err.get("error") or detail
                except ValueError:
                    pass
                hint = f"ragbase 服务返回 HTTP {response.status_code}：{detail}"
                print(hint, file=err, flush=True)
                if not is_notification:
                    _write_line(out, _error_payload(req_id, TRANSPORT_ERROR, hint))
                continue

            try:
                body = response.json()
            except ValueError as exc:
                hint = f"ragbase 服务返回了非 JSON 响应：{exc}"
                print(hint, file=err, flush=True)
                if not is_notification:
                    _write_line(out, _error_payload(req_id, TRANSPORT_ERROR, hint))
                continue

            _write_line(out, body)
        return 0
    finally:
        if owns_client:
            http.close()
