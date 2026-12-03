"""Archive proven training outputs and switch the local FAQ service atomically."""

import json
import shutil
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Annotated
from uuid import UUID, uuid4

import torch
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from dataset_workflow import write_json
from training_data import MODELS, Experiment
from .course import apply
from .experiments import MODEL_TYPES, ExperimentWorkspace, RunConfig, TrainingConflict
from .service import FAQService


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        from hashlib import file_digest
        return file_digest(handle, "sha256").hexdigest()


def original_version(model_id: str) -> str:
    return f"original-{model_id}"


class ModelRegistry:
    def __init__(self, runs: ExperimentWorkspace):
        self.runs = runs
        self.project = runs.data.project
        self.runtime = runs.data.runtime
        self.root = self.runtime / "model_versions"
        self.selection_path = self.runtime / "active_models.json"
        self.original: FAQService | None = None
        self.active = {model: original_version(model) for model in MODELS}
        self.loaded_at: datetime | None = None
        self.lock = RLock()

    def encoding_hash(self) -> str:
        fingerprint = sha256()
        for name in ("config.json", "vocab.json"):
            fingerprint.update((self.project / name).read_bytes())
        return fingerprint.hexdigest()

    def info(self, version: str) -> dict:
        for model in MODELS:
            if version == original_version(model):
                return {"id": version, "model": model, "name": "原始推理权重", "run_id": None,
                        "filename": Experiment(model).checkpoint_path.name}
        try:
            folder = self.root / str(UUID(version))
        except ValueError:
            raise FileNotFoundError(version) from None
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    def path(self, info: dict) -> Path:
        return (self.project / Experiment(info["model"]).checkpoint_path if info["run_id"] is None
                else self.root / info["id"] / "weights.pth")

    def catalogue(self, evaluations) -> dict:
        with self.lock:
            original = [self.info(original_version(model)) for model in MODELS]
            versions = [self.info(path.parent.name) for path in sorted(self.root.glob("*/manifest.json"))]
            for item in original:
                archived = evaluations[item["model"]]
                item["metrics"] = archived.classification.model_dump(mode="json") if archived.classification else None
                item["best_epoch"] = archived.best_validation_loss.epoch if archived.best_validation_loss else None
                item["best_validation_loss"] = archived.best_validation_loss.value if archived.best_validation_loss else None
                item["duration_seconds"] = None
                item["epochs"] = archived.recorded_epochs
            for item in [*original, *versions]:
                file = self.path(item)
                item["size_bytes"] = file.stat().st_size if file.is_file() else None
                item["active"] = self.original is not None and self.active[item["model"]] == item["id"]
            registered = {item["run_id"] for item in versions}
            completed = [{"id": row["id"], "model": row["config"]["model"], "epochs": row["epoch"],
                          "best_epoch": row["best_epoch"]} for row in self.runs.list()
                         if row["status"] == "completed" and row["id"] not in registered]
            return {"versions": [*original, *versions], "completed_runs": completed}

    def register(self, run_id: UUID, name: str) -> dict:
        run = self.runs.get(run_id)
        if run["status"] != "completed" or run["test"] is None:
            raise TrainingConflict("只有完成测试评估的实验可以登记版本。")
        with self.lock:
            for file in self.root.glob("*/manifest.json"):
                existing = self.info(file.parent.name)
                if existing["run_id"] == str(run_id):
                    return existing
            config = RunConfig.model_validate(run["config"])
            pairs = self.runs.data.training_pairs(config.split_id, config.augmentation_id)
            if run["inputs_sha256"] != self.runs.inputs_digest(pairs):
                raise TrainingConflict("实验输入或编码已变化，无法核对版本兼容性。")
            source = self.runs.folder(run_id) / "best.pth"
            checkpoint = torch.load(self.runs.folder(run_id) / "latest.pt", map_location="cpu", weights_only=True)
            best = torch.load(source, map_location="cpu", weights_only=True)
            if best.keys() != checkpoint["best_weights"].keys() or any(
                not torch.equal(best[key], tensor) for key, tensor in checkpoint["best_weights"].items()
            ):
                raise TrainingConflict("最佳权重与实验检查点不一致。")
            ident = str(uuid4())
            folder = self.root / ident
            folder.mkdir(parents=True)
            destination = folder / "weights.pth"
            shutil.copyfile(source, destination)
            info = {"id": ident, "run_id": str(run_id), "model": config.model,
                    "name": name.strip() or f"{config.model.upper()} · {str(run_id)[:8]}",
                    "filename": f"{config.model}-{ident[:8]}.pth", "encoding_sha256": self.encoding_hash(),
                    "weight_sha256": digest(destination), "dropout": config.dropout,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "epochs": run["epoch"], "best_epoch": run["best_epoch"],
                    "best_validation_loss": run["best_validation_loss"],
                    "duration_seconds": run["duration_seconds"], "metrics": run["test"]}
            write_json(folder / "manifest.json", info)
            return info

    def build(self, active: dict[str, str]) -> FAQService:
        if self.original is None:
            raise TrainingConflict("原模型服务尚未就绪，请检查本机权重。")
        models = dict(self.original.loaded_models)
        cfg = self.original.encoding_config
        encoding = self.encoding_hash()
        for key, version in active.items():
            if version == original_version(key):
                continue
            info = self.info(version)
            path = self.path(info)
            if info["model"] != key or info["encoding_sha256"] != encoding or info["weight_sha256"] != digest(path):
                raise TrainingConflict("版本的模型类型、词表或权重校验不匹配。")
            # A meta initialization also avoids consuming a running training job's random state.
            with torch.device("meta"):
                model = MODEL_TYPES[key](cfg.vocab_size, cfg.embedding_dim, dropout=info["dropout"])
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True, assign=True)
            models[MODELS[key]] = model.eval()
        if all(version == original_version(key) for key, version in active.items()):
            return self.original
        return self.original.with_models(models)

    def restore(self, service: FAQService) -> FAQService:
        self.original = service
        if not self.selection_path.is_file():
            return service
        selection = json.loads(self.selection_path.read_text(encoding="utf-8"))
        if not isinstance(selection, dict) or selection.keys() != MODELS.keys():
            raise ValueError("版本选择文件格式无效。")
        replacement = self.build(selection)
        self.active = selection
        self.loaded_at = datetime.now(timezone.utc)
        return replacement

    def activate(self, version: str, app_state) -> dict:
        with self.lock:
            info = self.info(version)
            active = {**self.active, info["model"]: info["id"]}
            try:
                replacement = self.build(active)
            except RuntimeError as error:
                raise TrainingConflict("模型结构和所选权重不兼容。") from error
            self.runtime.mkdir(parents=True, exist_ok=True)
            write_json(self.selection_path, active)
            app_state.faq_service = replacement
            self.active = active
            self.loaded_at = datetime.now(timezone.utc)
            return info

    def export(self, version: str) -> FileResponse:
        info = self.info(version)
        file = self.path(info)
        if not file.is_file():
            raise FileNotFoundError(version)
        if info["run_id"] is not None and digest(file) != info["weight_sha256"]:
            raise TrainingConflict("版本权重校验不通过。")
        return FileResponse(file, filename=info["filename"], media_type="application/octet-stream")


class NewVersion(BaseModel):
    run_id: UUID
    name: str = Field(default="", max_length=80)


router = APIRouter(prefix="/api/models/versions", tags=["模型版本"])


def registry(request: Request) -> ModelRegistry:
    return request.app.state.model_registry


Registry = Annotated[ModelRegistry, Depends(registry)]


@router.get("")
def list_versions(request: Request, local: Registry) -> dict:
    state = request.app.state.management
    if state is None:
        raise HTTPException(503, "模型资料尚未就绪。")
    return apply(local.catalogue, state.evaluations)


@router.post("", status_code=201)
def register_version(body: NewVersion, local: Registry) -> dict:
    return apply(local.register, body.run_id, body.name)


@router.post("/{version_id}/activate")
def activate_version(version_id: str, request: Request, local: Registry) -> dict:
    return apply(local.activate, version_id, request.app.state)


@router.get("/{version_id}/export")
def export_version(version_id: str, local: Registry) -> FileResponse:
    return apply(local.export, version_id)
