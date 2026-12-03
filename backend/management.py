"""Read-only management views over the loaded inference service and local artifacts."""

import csv
import logging
import sqlite3
import stat
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path as PathParameter, Query, Request
from pydantic import ValidationError

from faq import FAQ_FILENAME, FAQEntry, load_faq
from inference import RECALL_LIMIT
from retrieval import ACTIVE_POLICY_NAME
from training_data import MODELS, Experiment, read_history, read_json

from .history import HistoryStore
from .management_schemas import (
    ArchitectureInfo, CatalogFAQ, CatalogInfo, CategoryCount, ClassificationMetrics,
    ConfusionMatrix, EncodingInfo, EpochMetric, HistoryDetail, HistoryItem, HistoryStatus,
    LocalFile, ModelEvaluation, ModelInfo, Page, RetrievalBenchmark, RetrievalConfig,
    RetrievalEvaluation, SystemOverview, TrainingCheckpoint,
)
from .schemas import HealthResponse, SearchDecision
from .service import FAQService, TOP_K


logger = logging.getLogger(__name__)
UNAVAILABLE_CODE = "faq_service_unavailable"
HISTORY_UNAVAILABLE_CODE = "history_unavailable"
FAQ_SOURCE = Path("data") / FAQ_FILENAME
BENCHMARK_SOURCE = Path("evaluation/intent_fusion_results.json")
router = APIRouter(prefix="/api")


@dataclass(frozen=True)
class ManagementState:
    started_at: datetime
    faq_entries: tuple[FAQEntry, ...] | None
    faq: CatalogInfo
    encoding_source: LocalFile
    vocabulary_source: LocalFile
    models: dict[str, ModelInfo]
    evaluations: dict[str, ModelEvaluation]
    benchmark: RetrievalEvaluation


def health_snapshot(service: FAQService | None) -> HealthResponse:
    if service is None:
        return HealthResponse(
            status="unavailable", faq_count=0, models=[], device=None, error_code=UNAVAILABLE_CODE,
        )
    return HealthResponse(
        status="ready", faq_count=service.faq_count,
        models=[name for name, _ in service.loaded_models], device="cpu",
    )


def local_file(project_dir: Path, relative: Path) -> LocalFile:
    path = relative.as_posix()
    try:
        info = (project_dir / relative).stat()
    except FileNotFoundError:
        return LocalFile(path=path, status="missing")
    except OSError:
        return LocalFile(path=path, status="invalid")
    if not stat.S_ISREG(info.st_mode):
        return LocalFile(path=path, status="invalid")
    return LocalFile(
        path=path, status="present", size_bytes=info.st_size,
        modified_at=datetime.fromtimestamp(info.st_mtime, timezone.utc),
    )


def read_artifact[T](
    project_dir: Path, relative: Path, reader: Callable[[Path], T],
) -> tuple[LocalFile, T | None]:
    source = local_file(project_dir, relative)
    if source.status != "present":
        return source, None
    try:
        return source, reader(project_dir / relative)
    except FileNotFoundError:
        return LocalFile(path=source.path, status="missing"), None
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error):
        logger.warning("无法读取管理资料 %s", relative, exc_info=True)
        return source.model_copy(update={"status": "invalid"}), None


def read_classification(path: Path) -> ClassificationMetrics:
    data = read_json(path)
    matrix = data["confusion_matrix"]
    if (not isinstance(matrix, list) or len(matrix) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
            or any(type(count) is not int or count < 0 for row in matrix for count in row)):
        raise ValueError("混淆矩阵必须是 2×2 的非负整数矩阵")
    values = {key: data[key] for key in ("accuracy", "precision", "recall", "f1")}
    if any(type(value) not in (float, int) or not 0 <= value <= 1 for value in values.values()):
        raise ValueError("分类指标不在 0 到 1 之间")
    return ClassificationMetrics(
        **values, test_loss=data.get("test_loss"),
        confusion_matrix=ConfusionMatrix(values=matrix),
        sample_count=sum(sum(row) for row in matrix),
    )


def read_benchmark(path: Path) -> RetrievalBenchmark:
    data = read_json(path)
    summary = data["summary"]
    return RetrievalBenchmark(
        policy=data["active_policy"], scope=data["test_scope"], queries=summary["queries"],
        recalled_at_20=summary["recalled_at_20"],
        methods=summary["methods"],
    )


def build_management(
    project_dir: Path, started_at: datetime, service: FAQService | None, loaded_at: datetime | None,
) -> ManagementState:
    if service is None:
        source, entries = read_artifact(project_dir, FAQ_SOURCE, load_faq)
    else:
        source, entries = local_file(project_dir, FAQ_SOURCE), service.entries
    counts = Counter(entry.category for entry in entries or ())
    categories = [
        CategoryCount(category=name, count=count)
        for name, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0] or ""))
    ]
    catalog = CatalogInfo(count=len(entries) if entries is not None else None, categories=categories, source=source)

    models = {}
    evaluations = {}
    loaded = dict(service.loaded_models) if service is not None else {}
    encoding = EncodingInfo(**asdict(service.encoding_config)) if service is not None else None
    for key, name in MODELS.items():
        experiment = Experiment(key)
        checkpoint = local_file(project_dir, experiment.checkpoint_path)
        model = loaded.get(name)
        if model is None:
            models[key] = ModelInfo(model_id=key, name=name, status="unavailable", checkpoint=checkpoint)
        else:
            parameters = tuple(model.parameters())
            first = parameters[0]
            models[key] = ModelInfo(
                model_id=key, name=name, status="loaded", checkpoint=checkpoint, loaded_at=loaded_at,
                device=first.device.type, dtype=str(first.dtype).removeprefix("torch."), eval_mode=not model.training,
                parameter_count=sum(parameter.numel() for parameter in parameters), encoding=encoding,
                architecture=ArchitectureInfo(
                    class_name=type(model).__name__, hidden_dim=model.encoder.hidden_size,
                    recurrent_layers=model.encoder.num_layers, bidirectional=model.encoder.bidirectional,
                    dropout=model.dropout.p,
                ),
            )

        test_source, classification = read_artifact(project_dir, experiment.test_path, read_classification)
        history_source, history = read_artifact(project_dir, experiment.history_path, read_history)
        experiment.history = history or {}
        best_accuracy = experiment.best("val_acc")
        best_loss = experiment.best("val_loss", lowest=True)
        evaluations[key] = ModelEvaluation(
            model_id=key, name=name, test_source=test_source, history_source=history_source,
            classification=classification, history=history,
            recorded_epochs=experiment.epochs if history is not None else None,
            best_validation_accuracy=EpochMetric(epoch=best_accuracy[0], value=best_accuracy[1]) if best_accuracy else None,
            best_validation_loss=EpochMetric(epoch=best_loss[0], value=best_loss[1]) if best_loss else None,
        )
    benchmark_source, benchmark = read_artifact(project_dir, BENCHMARK_SOURCE, read_benchmark)
    return ManagementState(
        started_at=started_at, faq_entries=entries, faq=catalog,
        encoding_source=local_file(project_dir, Path("config.json")),
        vocabulary_source=local_file(project_dir, Path("vocab.json")),
        models=models, evaluations=evaluations,
        benchmark=RetrievalEvaluation(source=benchmark_source, benchmark=benchmark),
    )


def get_management(request: Request) -> ManagementState:
    state = request.app.state.management
    if state is None:
        raise HTTPException(status_code=503, detail={"code": "management_unavailable", "message": "管理数据尚未就绪。"})
    return state


def history_unavailable() -> HTTPException:
    return HTTPException(status_code=503, detail={"code": HISTORY_UNAVAILABLE_CODE, "message": "本地查询历史暂不可用。"})


def get_history(request: Request) -> HistoryStore:
    store = request.app.state.history_store
    if store is None:
        raise history_unavailable()
    return store


Management = Annotated[ManagementState, Depends(get_management)]
History = Annotated[HistoryStore, Depends(get_history)]
PageNumber = Annotated[int, Query(ge=1, le=2_147_483_647)]
PageSize = Annotated[int, Query(ge=1, le=100)]
Keyword = Annotated[str, Query(max_length=1000)]


def active_model_info(request: Request, model: ModelInfo) -> ModelInfo:
    registry = request.app.state.model_registry
    with registry.lock:
        version = registry.active[model.model_id]
        if version.startswith("original-"):
            return model
        info = registry.info(version)
        relative = registry.path(info).relative_to(registry.runtime)
        checkpoint = local_file(registry.runtime, relative).model_copy(
            update={"path": (Path("runtime") / relative).as_posix()},
        )
        return model.model_copy(update={"checkpoint": checkpoint, "loaded_at": registry.loaded_at,
                                        "architecture": model.architecture.model_copy(update={"dropout": info["dropout"]})
                                        if model.architecture is not None else None})


@router.get("/system/overview", tags=["系统总览"])
def overview(request: Request, state: Management) -> SystemOverview:
    history = HistoryStatus(status="unavailable", total=None)
    if (store := request.app.state.history_store) is not None:
        try:
            history = store.status()
        except (sqlite3.Error, ValidationError):
            logger.exception("读取本地历史统计失败")
    return SystemOverview(
        started_at=state.started_at, inference=health_snapshot(request.app.state.faq_service),
        faq=state.faq, encoding_source=state.encoding_source, vocabulary_source=state.vocabulary_source,
        models=[active_model_info(request, model) for model in state.models.values()], history=history,
        retrieval=RetrievalConfig(candidate_limit=RECALL_LIMIT, result_limit=TOP_K, policy=ACTIVE_POLICY_NAME),
        evaluation_models_available=sum(item.classification is not None for item in state.evaluations.values()),
        retrieval_benchmark_available=state.benchmark.benchmark is not None,
    )


@router.get("/faq", tags=["FAQ 数据管理"])
def list_faq(
    state: Management, page: PageNumber = 1, page_size: PageSize = 20, q: Keyword = "",
    category: Annotated[str, Query(max_length=128)] = "",
) -> Page[CatalogFAQ]:
    if state.faq_entries is None:
        raise HTTPException(status_code=503, detail={"code": "faq_catalog_unavailable", "message": "本地 FAQ 数据暂不可用。"})
    keyword = q.strip().casefold()
    category_filter = category.strip().casefold()
    selected = [
        entry for entry in state.faq_entries
        if (not category_filter or (entry.category or "").casefold() == category_filter)
        and (not keyword or any(keyword in text.casefold() for text in (entry.faq_id, entry.question, entry.answer)))
    ]
    start = (page - 1) * page_size
    return Page[CatalogFAQ](
        items=[CatalogFAQ(faq_id=entry.faq_id, standard_question=entry.question, answer=entry.answer,
                          category=entry.category) for entry in selected[start:start + page_size]],
        total=len(selected), page=page, page_size=page_size,
    )


@router.get("/models", tags=["模型管理"])
def list_models(request: Request, state: Management) -> list[ModelInfo]:
    return [active_model_info(request, model) for model in state.models.values()]


@router.get("/models/{model_id}", tags=["模型管理"])
def model_detail(model_id: str, request: Request, state: Management) -> ModelInfo:
    if (item := state.models.get(model_id.casefold())) is None:
        raise HTTPException(status_code=404, detail={"code": "model_not_found", "message": "模型编号不存在。"})
    return active_model_info(request, item)


@router.get("/training/checkpoints", tags=["训练管理"])
def list_training_checkpoints(state: Management) -> list[TrainingCheckpoint]:
    """Return the local weights loaded by the server and the archived experiment results."""
    checkpoints = []
    for key, model in state.models.items():
        evaluation = state.evaluations[key]
        # Both training loops saved weights when the validation loss decreased.
        best_loss = evaluation.best_validation_loss
        checkpoints.append(TrainingCheckpoint(
            model_id=key, name=model.name, filename=Path(model.checkpoint.path).name,
            checkpoint=model.checkpoint, load_status=model.status, device=model.device,
            best_epoch=best_loss.epoch if best_loss is not None else None,
            best_validation_accuracy=evaluation.best_validation_accuracy,
            best_validation_loss=best_loss, test_metrics=evaluation.classification,
            history_source=evaluation.history_source, test_source=evaluation.test_source,
        ))
    return checkpoints


@router.get("/evaluations", tags=["模型评估"])
def list_evaluations(state: Management) -> list[ModelEvaluation]:
    return list(state.evaluations.values())


@router.get("/evaluations/retrieval", tags=["模型评估"])
def retrieval_evaluation(state: Management) -> RetrievalEvaluation:
    return state.benchmark


@router.get("/evaluations/{model_id}", tags=["模型评估"])
def model_evaluation(model_id: str, state: Management) -> ModelEvaluation:
    if (item := state.evaluations.get(model_id.casefold())) is None:
        raise HTTPException(status_code=404, detail={"code": "model_not_found", "message": "模型编号不存在。"})
    return item


@router.get("/history", tags=["查询历史"])
def list_history(
    store: History, page: PageNumber = 1, page_size: PageSize = 20, q: Keyword = "",
    decision: SearchDecision | None = None,
) -> Page[HistoryItem]:
    try:
        return store.list(page, page_size, q.strip(), decision)
    except (sqlite3.Error, ValidationError):
        logger.exception("读取本地历史失败")
        raise history_unavailable() from None


@router.get("/history/{history_id}", tags=["查询历史"])
def history_detail(
    history_id: Annotated[int, PathParameter(ge=1, le=2**63 - 1)], store: History,
) -> HistoryDetail:
    try:
        item = store.get(history_id)
    except (sqlite3.Error, ValidationError):
        logger.exception("读取本地历史快照失败")
        raise history_unavailable() from None
    if item is None:
        raise HTTPException(status_code=404, detail={"code": "history_not_found", "message": "查询历史不存在。"})
    return item
