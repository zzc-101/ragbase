"""内部服务独立 ASGI 入口。"""
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Query
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from ragbase.api.auth import key_matches
from ragbase.config import InternalSettings
from ragbase.internal.schemas import KBID, DOCID, Create, Patch, Preview, Slicing, Upload, Retrieve
from ragbase.internal.search import retrieve
from ragbase.ingest.parser import sanitize_filename, SUPPORTED_EXTS
from ragbase.internal.service import Failure, Service, validate

BASE = "/internal/v1/kb"
KB = BASE + "/{kb_id}"
DOCUMENT = KB + "/documents/{doc_id}"
logger = logging.getLogger("ragbase.internal")


def error(request, exc):
    if not isinstance(exc, Failure):
        exc = Failure(exc.status_code if isinstance(exc, HTTPException) else 422)
    return JSONResponse(dict(error_key=exc.key, message="资源不存在" if exc.status == 404 else "请求未完成",
                             trace_id=request.state.trace, retryable=exc.retryable),
                        exc.status, headers={"Retry-After": "1"} if exc.retryable else {})


def identity(request):
    return (request.state.ws, request.method, request.url.path, request.headers["Idempotency-Key"])


async def limited(request, limit):
    total = 0
    async for block in request.stream():
        total += len(block)
        if total > limit:
            raise Failure(413, "PAYLOAD_TOO_LARGE")
        yield block


@asynccontextmanager
async def multipart(request, limit):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise Failure()
    parser = MultiPartParser(request.headers, limited(request, limit + 65536), max_files=1, max_fields=4)
    try:
        form = await parser.parse()
    except MultiPartException:
        raise Failure()
    try:
        yield form
    finally:
        await form.close()


async def body(request, model):
    try:
        data = json.loads(b"".join([part async for part in limited(request, 4 << 20)]))
    except ValueError:
        raise Failure()
    if not isinstance(data, dict):
        raise Failure()
    if data.get("workspace_id", request.state.ws) != request.state.ws:
        raise Failure(403, "WORKSPACE_MISMATCH")
    if model is not Retrieve:
        data.pop("workspace_id", None)
    return model.model_validate(data)


def create_app(settings=None):
    settings = settings or InternalSettings()
    root = validate(settings)

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = Service(settings, root)
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)
    for kind in (HTTPException, Failure, ValidationError, RequestValidationError):
        app.add_exception_handler(kind, error)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        start = time.monotonic()
        h = request.headers
        trace = h.get("X-Trace-Id", "")
        if (not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", trace) or trace in h.getlist("X-Internal-Token")
                or key_matches(trace, settings.internal_token)):
            trace = uuid4().hex
        request.state.trace = trace
        path = request.url.path
        request.state.ws = "-"
        try:
            if (request.method, path) != ("GET", "/health"):
                if len(h.getlist("X-Internal-Token")) != 1 or not key_matches(
                        h["X-Internal-Token"], settings.internal_token):
                    raise Failure(401, "INTERNAL_UNAUTHORIZED")
                if "origin" in h or "sec-fetch-site" in h:
                    raise Failure(403, "INTERNAL_UNAUTHORIZED")
                ws = h.get("X-Workspace-Id", "")
                if len(h.getlist("X-Workspace-Id")) != 1 or not re.fullmatch(r"ws_[A-Za-z0-9_-]{1,33}", ws):
                    raise Failure()
                request.state.ws = ws
                if request.method in ("POST", "PATCH", "DELETE") and not (
                        path == BASE + "/retrieve" or path.endswith("/preview")):
                    if len(h.getlist("Idempotency-Key")) != 1 or not re.fullmatch(
                            r"[!-~]{1,128}", h["Idempotency-Key"]):
                        raise Failure()
            if request.method in ("DELETE", "GET"):
                async for part in limited(request, 65536):
                    if part:
                        raise Failure()
            request.state.start = start
            result = await call_next(request)
            if int(result.headers.get("content-length", 0)) > 4 << 20:
                raise Failure(413, "PAYLOAD_TOO_LARGE")
        except TimeoutError:
            result = error(request, Failure(504, "RETRIEVAL_TIMEOUT"))
        except Failure as exc:
            result = error(request, exc)
        except Exception:
            result = error(request, Failure(500, "INTERNAL_ERROR"))
        result.headers["X-Trace-Id"] = request.state.trace
        params = request.path_params
        resources = {k: v for k, v in params.items() if re.fullmatch(r"(kb|doc|job)_[A-Za-z0-9_-]{1,33}", v)}
        if hasattr(request.state, "libraries"):
            resources["kb_ids"] = request.state.libraries
        logger.info("trace_id=%s ws=%s route=%s resources=%s status=%d ms=%d", request.state.trace,
                    request.state.ws, getattr(request.scope.get("route"), "path", "-"), resources,
                    result.status_code, (time.monotonic() - start) * 1000)
        return result

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post(BASE, status_code=201)
    async def create(request: Request):
        data = (await body(request, Create)).model_dump()
        request.state.libraries = [data["kb_id"]]
        if data["chunk_overlap"] >= data["chunk_size"]:
            raise Failure()
        service = app.state.service
        return await run_in_threadpool(service.write, identity(request), data,
                                       lambda conn: service.create(conn, request.state.ws, data))

    @app.post(BASE + "/retrieve")
    async def search(request: Request):
        try:
            async with asyncio.timeout(settings.internal_timeout):
                return await run_search(request)
        except TimeoutError:
            raise Failure(504, "RETRIEVAL_TIMEOUT")

    async def run_search(request):
        data = await body(request, Retrieve)
        request.state.libraries = data.kb_ids
        if len(set(data.kb_ids)) != len(data.kb_ids):
            raise Failure()
        service = app.state.service
        if not service.slots.acquire(blocking=False):
            raise Failure(429, "CAPACITY_EXCEEDED")
        future = service.readers.submit(retrieve, service, data, request.state.start)
        future.add_done_callback(lambda _: service.slots.release())
        return await asyncio.wrap_future(future)

    @app.get(KB)
    def detail(request: Request, kb_id: KBID):
        return app.state.service.describe(request.state.ws, kb_id)

    @app.patch(KB)
    async def patch(request: Request, kb_id: KBID):
        data = (await body(request, Patch)).model_dump(exclude_unset=True)
        if not data or None in data.values():
            raise Failure()
        service = app.state.service
        return await run_in_threadpool(service.write, identity(request), data,
                                       lambda conn: service.patch(conn, request.state.ws, kb_id, data))

    @app.delete(KB)
    def delete(request: Request, kb_id: KBID):
        return app.state.service.delete(identity(request), kb_id)

    @app.post(KB + "/preview")
    async def preview(request: Request, kb_id: KBID):
        data = (await body(request, Preview)).model_dump(exclude_unset=True)
        return await run_in_threadpool(app.state.service.preview, request.state.ws, kb_id, data)

    @app.post(KB + "/rebuild", status_code=202)
    async def rebuild(request: Request, kb_id: KBID):
        data = (await body(request, Slicing)).model_dump(exclude_unset=True)
        return await run_in_threadpool(app.state.service.submit, identity(request), kb_id, data, request.state.trace)

    @app.get("/internal/v1/jobs/{job_id}")
    def job(request: Request, job_id: str):
        return app.state.service.job(request.state.ws, job_id)

    @app.get(DOCUMENT)
    def document(request: Request, kb_id: KBID, doc_id: DOCID,
                 revision: str | None = Query(None, pattern=r"^rev#[1-9][0-9]*$")):
        return app.state.service.document(request.state.ws, kb_id, doc_id, revision)

    @app.get(DOCUMENT + "/chunks")
    def browse(request: Request, kb_id: KBID, doc_id: DOCID, page: int = Query(1, ge=1),
               page_size: int = Query(20, ge=1, le=100)):
        return app.state.service.browse(request.state.ws, kb_id, doc_id, page, page_size)

    @app.delete(DOCUMENT)
    def remove(request: Request, kb_id: KBID, doc_id: DOCID):
        return app.state.service.delete(identity(request), kb_id, doc_id)

    @app.post(KB + "/documents", status_code=202)
    async def upload(request: Request, kb_id: KBID):
        service = app.state.service
        service.library(request.state.ws, kb_id)
        async with multipart(request, settings.max_upload_mb << 20) as form:
            if len(form) != len(form.multi_items()):
                raise Failure()
            fields = dict(form)
            file = fields.pop("file", None)
            if fields.pop("workspace_id", request.state.ws) != request.state.ws:
                raise Failure(403, "WORKSPACE_MISMATCH")
            data = Upload.model_validate(fields).model_dump()
            if not isinstance(file, UploadFile) or not file.filename:
                raise Failure()
            for name in (file.filename, data["doc_name"]):
                if sanitize_filename(name) != name:
                    raise Failure()
            suffix = Path(file.filename).suffix.lower()
            if suffix not in SUPPORTED_EXTS:
                raise Failure(415, "UNSUPPORTED_FILE_TYPE")
            stage = root / ("stage_" + uuid4().hex)
            try:
                data.update(suffix=suffix, filename=file.filename,
                            sha256=await run_in_threadpool(save, file.file, stage, settings.max_upload_mb << 20))
                return await run_in_threadpool(service.submit, identity(request), kb_id, data, request.state.trace, stage)
            finally:
                stage.unlink(missing_ok=True)

    return app


def save(source, path, limit):
    checksum = hashlib.sha256()
    with path.open("xb") as target:
        while chunk := source.read(65536):
            if target.tell() + len(chunk) > limit:
                raise Failure(413, "PAYLOAD_TOO_LARGE")
            checksum.update(chunk)
            target.write(chunk)
        if not target.tell():
            raise Failure()
        target.flush()
        os.fsync(target.fileno())
    return checksum.hexdigest()
