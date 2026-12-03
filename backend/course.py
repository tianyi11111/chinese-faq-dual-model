"""HTTP routes for local datasets and separate training jobs."""

import json
from collections.abc import Callable
from typing import Annotated, Literal
from uuid import UUID

import torch
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from dataset_workflow import DatasetWorkspace
from dataset_import import ImportSource, MAX_IMPORT_BYTES, process_import
from .experiments import ExperimentWorkspace, RunConfig, TrainingConflict


router = APIRouter(prefix="/api")
Percent = Annotated[int, Field(ge=1, le=98, strict=True)]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]


class SplitRequest(BaseModel):
    ratios: tuple[Percent, Percent, Percent]
    seed: Seed = 42


class AugmentationRequest(BaseModel):
    split_id: UUID | None = None
    count: int = Field(default=10, ge=1, le=500, strict=True)
    seed: Seed = 42
    style: Literal["polite", "synonym", "keyword", "perturb", "mixed"] = "polite"


def workspace(request: Request) -> ExperimentWorkspace:
    return request.app.state.experiments


def datasets(request: Request) -> DatasetWorkspace:
    return workspace(request).data


def apply(action: Callable, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except FileNotFoundError:
        raise HTTPException(404, "相关本地文件或实验不存在。") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except TrainingConflict as error:
        raise HTTPException(409, str(error)) from error


Datasets = Annotated[DatasetWorkspace, Depends(datasets)]
Experiments = Annotated[ExperimentWorkspace, Depends(workspace)]


@router.get("/dataset/statistics", tags=["课程数据"])
def statistics(data: Datasets) -> dict:
    return apply(data.statistics)


async def import_file(request: Request, data: DatasetWorkspace, source: ImportSource, *, save: bool):
    try:
        mapping = json.loads(request.headers.get("X-FAQ-Column-Mapping", "{}"))
        if not isinstance(mapping, dict) or not all(isinstance(value, str) for value in mapping.values()):
            raise ValueError
    except ValueError:
        raise HTTPException(422, "字段映射应为目标字段到源标题的 JSON 对象。") from None
    contents = bytearray()
    async for chunk in request.stream():
        if len(contents) + len(chunk) > MAX_IMPORT_BYTES:
            raise HTTPException(413, "文件超过 128 MiB。")
        contents.extend(chunk)
    return await run_in_threadpool(apply, process_import, data.runtime, source, bytes(contents),
                                   save=save, mapping=mapping)


@router.post("/dataset/imports/{source}/preview", tags=["课程数据"])
async def preview_import_file(source: ImportSource, request: Request, data: Datasets) -> dict:
    return await import_file(request, data, source, save=False)


@router.post("/dataset/imports/{source}", tags=["课程数据"])
async def apply_import_file(source: ImportSource, request: Request, data: Datasets) -> dict:
    return await import_file(request, data, source, save=True)


@router.post("/dataset/splits/preview", tags=["课程数据"])
def preview_split(body: SplitRequest, data: Datasets) -> dict:
    return apply(data.split, body.ratios, body.seed, save=False)


@router.post("/dataset/splits", tags=["课程数据"], status_code=201)
def save_split(body: SplitRequest, data: Datasets) -> dict:
    return apply(data.split, body.ratios, body.seed, save=True)


@router.post("/dataset/augmentations/preview", tags=["课程数据"])
def preview_augmentation(body: AugmentationRequest, data: Datasets) -> dict:
    return apply(data.augment, body.split_id, body.count, body.seed, save=False, style=body.style)


@router.post("/dataset/augmentations", tags=["课程数据"], status_code=201)
def save_augmentation(body: AugmentationRequest, data: Datasets) -> dict:
    return apply(data.augment, body.split_id, body.count, body.seed, save=True, style=body.style)


@router.get("/training/capabilities", tags=["课程训练"])
def capabilities() -> dict:
    return {"devices": ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]}


@router.get("/training/runs", tags=["课程训练"])
def runs(store: Experiments) -> list[dict]:
    return apply(store.list)


@router.post("/training/runs", tags=["课程训练"], status_code=202)
def start(body: RunConfig, store: Experiments) -> dict:
    return apply(store.start, body)


@router.post("/training/batches", tags=["课程训练"], status_code=202)
def start_batch(body: tuple[RunConfig, RunConfig], store: Experiments) -> list[dict]:
    return apply(store.start_batch, body)


@router.get("/training/runs/{run_id}", tags=["课程训练"])
def run(run_id: UUID, store: Experiments) -> dict:
    return apply(store.get, run_id)


@router.post("/training/runs/{run_id}/pause", tags=["课程训练"], status_code=202)
def pause(run_id: UUID, store: Experiments) -> dict:
    return apply(store.pause, run_id)


@router.post("/training/runs/{run_id}/resume", tags=["课程训练"], status_code=202)
def resume(run_id: UUID, store: Experiments) -> dict:
    return apply(store.resume, run_id)
