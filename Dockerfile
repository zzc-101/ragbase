# syntax=docker/dockerfile:1
# ragbase（CPU 版）：单文件双目标构建（组件版 internal / 完整版 full，默认 full）。
#   完整版：docker build -t ragbase .  （或 docker compose up -d --build）
#   组件版：docker build --target internal -t ragbase-internal .  （或 docker compose -f docker-compose.internal.yml up -d --build）
# 完整版镜像不含模型权重，首次启动前运行：
#   docker compose run --rm ragbase models download      （国内网络加 HF_ENDPOINT=https://hf-mirror.com）

# ---- 阶段 1：构建 Web 界面 ------------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
RUN corepack enable
COPY web/package.json web/pnpm-lock.yaml ./
RUN --mount=type=cache,id=pnpm-store,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile
COPY web/ ./
RUN pnpm build

# ---- 阶段 2：Python 构建底座 ----------------------------------------------------------------
FROM python:3.12-slim AS builder-base
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app

# ---- 阶段 3：运行时公共底座 -----------------------------------------------------------------
FROM python:3.12-slim AS runtime-base
# libgomp1：onnxruntime（chromadb 依赖）在 slim 镜像上需要
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 ragbase
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    CHROMA_TELEMETRY_DISABLED=true \
    ANONYMIZED_TELEMETRY=False

# ---- 目标 A：组件版（ragbase.internal，核心依赖 + postgres/pgvector，无前端、无本地 ML）-------
FROM builder-base AS builder-internal
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra postgres --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra postgres --no-editable

FROM runtime-base AS internal
RUN mkdir -p /data /tmp/ragbase-runtime \
    && chown ragbase:ragbase /data /tmp/ragbase-runtime
COPY --from=builder-internal /opt/venv /opt/venv
# RAG_HOME 与 RAG_INTERNAL_ROOT 必须为不重叠的绝对目录；仅支持单进程单 worker
ENV RAG_HOME=/tmp/ragbase-runtime \
    RAG_INTERNAL_ROOT=/data \
    RAG_INTERNAL_ENABLED=true \
    RAG_HOST=0.0.0.0 \
    RAG_PORT=18081 \
    HF_HUB_OFFLINE=1
USER ragbase
WORKDIR /data
VOLUME ["/data"]
EXPOSE 18081
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import http.client, os; c = http.client.HTTPConnection('127.0.0.1', int(os.environ.get('RAG_PORT', '18081')), timeout=4); c.request('GET', '/health'); assert c.getresponse().status == 200"]
ENTRYPOINT ["python", "-m", "ragbase.internal"]

# ---- 目标 B：完整版（默认目标：含 Web 界面与全部可选依赖）-------------------------------------
FROM builder-base AS builder-full
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra full --no-install-project
COPY src ./src
COPY --from=web /web/dist ./src/ragbase/web/dist
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra full --no-editable

FROM runtime-base AS full
RUN mkdir -p /data /models \
    && chown ragbase:ragbase /data /models
COPY --from=builder-full /opt/venv /opt/venv
ENV RAG_HOME=/data \
    HF_HOME=/models \
    RAG_DEVICE=cpu
USER ragbase
WORKDIR /data
# /data = 项目主目录（RAG_HOME）：data/ 文档、chroma_db/ 索引、.env 等；/models = Hugging Face 模型缓存
VOLUME ["/data", "/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import http.client; c = http.client.HTTPConnection('127.0.0.1', 8000, timeout=4); c.request('GET', '/health'); assert c.getresponse().status == 200"]
ENTRYPOINT ["ragbase"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
