"""ragbase MCP（Model Context Protocol）服务端与 stdio 桥接。

- MCPServer：无状态 JSON-RPC 2.0 处理器，挂载到 FastAPI 的 /mcp（Streamable HTTP），复用服务进程内的检索流水线与鉴权。
- run_stdio_bridge：轻量 stdio 桥接（ragbase mcp），将本地 MCP 客户端的 stdin/stdout 转发到运行中的 HTTP /mcp 端点。
"""
from ragbase.mcp.bridge import run_stdio_bridge
from ragbase.mcp.server import MCPServer

__all__ = ["MCPServer", "run_stdio_bridge"]
