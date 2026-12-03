"""Expose the shared Chinese FAQ inference service over HTTP."""

import logging
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from inference import PROJECT_DIR
from dataset_workflow import DatasetWorkspace
from local_runtime import local_http_origin

from .course import router as course_router
from .experiments import ExperimentWorkspace
from .history import HistoryStore
from .management import UNAVAILABLE_CODE, build_management, health_snapshot, router as management_router
from .model_registry import ModelRegistry, router as model_registry_router
from .schemas import FAQDetail, HealthResponse, SearchRequest, SearchResponse
from .service import FAQService

logger = logging.getLogger(__name__)
DOCS_FILE = Path(__file__).with_name("api_docs.html")
HISTORY_ID_HEADER = "X-FAQ-History-Id"
HISTORY_STATUS_HEADER = "X-FAQ-History-Status"


def require_service(request: Request) -> FAQService:
    service = request.app.state.faq_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail={"code": UNAVAILABLE_CODE, "message": "FAQ 模型或数据未能加载，请检查服务日志。"},
        )
    return service


ServiceDependency = Annotated[FAQService, Depends(require_service)]


def create_app(
    project_dir: Path = PROJECT_DIR, *, history_path: Path | None = None, workspace_path: Path | None = None,
) -> FastAPI:
    database = history_path if history_path is not None else project_dir / "runtime" / "query_history.sqlite3"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        started_at = datetime.now(timezone.utc)
        loaded_at = None
        try:
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            service = await run_in_threadpool(FAQService.load, project_dir)
            application.state.faq_service = service
            loaded_at = datetime.now(timezone.utc)
            logger.info("FAQ 服务已加载两个 CPU 模型及 %d 条 FAQ", service.faq_count)
        except Exception:
            logger.exception("FAQ 服务初始化失败")
        application.state.management = await run_in_threadpool(
            build_management, project_dir, started_at, application.state.faq_service, loaded_at,
        )
        if application.state.faq_service is not None:
            try:
                application.state.faq_service = await run_in_threadpool(
                    application.state.model_registry.restore, application.state.faq_service,
                )
            except Exception:
                logger.exception("本机版本恢复失败，已载入原始推理模型")
        store = HistoryStore(database)
        try:
            await run_in_threadpool(store.initialize)
        except (OSError, sqlite3.Error):
            logger.exception("本地查询历史初始化失败")
        else:
            application.state.history_store = store
        try:
            await run_in_threadpool(application.state.experiments.restore_queue)
            yield
        finally:
            await run_in_threadpool(application.state.experiments.close)
            application.state.faq_service = None
            application.state.management = None
            application.state.history_store = None

    application = FastAPI(title="中文 FAQ 双模型 API", lifespan=lifespan, docs_url=None, redoc_url=None)
    application.state.faq_service = None
    application.state.management = None
    application.state.history_store = None
    application.state.experiments = ExperimentWorkspace(
        DatasetWorkspace(project_dir, workspace_path if workspace_path is not None else project_dir / "runtime"),
    )
    application.state.model_registry = ModelRegistry(application.state.experiments)

    try:
        frontend_origins = [
            local_http_origin(value) for value in os.getenv("FAQ_CORS_ORIGINS", "").split(",") if value.strip()
        ]
    except ValueError as error:
        raise ValueError(f"FAQ_CORS_ORIGINS {error}") from None
    if frontend_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=frontend_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            expose_headers=[HISTORY_ID_HEADER, HISTORY_STATUS_HEADER],
        )

    @application.get("/docs", include_in_schema=False)
    def local_docs() -> FileResponse:
        return FileResponse(DOCS_FILE, media_type="text/html", headers={
            "Content-Security-Policy": "default-src 'none'; connect-src 'self'; "
                                       "style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'",
        })

    @application.get("/redoc", include_in_schema=False)
    def local_redoc() -> RedirectResponse:
        return RedirectResponse("/docs")

    @application.get("/health", tags=["系统总览"], responses={503: {"model": HealthResponse}})
    def health(request: Request, response: Response) -> HealthResponse:
        status = health_snapshot(request.app.state.faq_service)
        if status.status == "unavailable":
            response.status_code = 503
        return status

    @application.post("/api/faq/search", tags=["智能问答"])
    def search(body: SearchRequest, service: ServiceDependency, request: Request, response: Response) -> SearchResponse:
        asked_at = datetime.now(timezone.utc)
        started = perf_counter()
        try:
            result = service.search(body.question)
        except Exception as error:
            logger.exception("FAQ 推理失败")
            raise HTTPException(
                status_code=500,
                detail={"code": "inference_failed", "message": "FAQ 推理失败，请稍后重试。"},
            ) from error
        latency_ms = round((perf_counter() - started) * 1000, 3)
        response.headers[HISTORY_STATUS_HEADER] = "unavailable"
        if (store := request.app.state.history_store) is not None:
            try:
                history_id = store.add(result, asked_at, latency_ms)
            except sqlite3.Error:
                logger.exception("本地查询历史写入失败")
            else:
                response.headers[HISTORY_ID_HEADER] = str(history_id)
                response.headers[HISTORY_STATUS_HEADER] = "stored"
        return result

    @application.get("/api/faq/{faq_id}", tags=["FAQ 数据管理"])
    def get_faq(faq_id: str, service: ServiceDependency) -> FAQDetail:
        item = service.get_faq(faq_id)
        if item is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "faq_not_found", "message": "未找到这个 FAQ 编号。"},
            )
        return item

    application.include_router(model_registry_router)
    application.include_router(management_router)
    application.include_router(course_router)
    return application


app = create_app()
