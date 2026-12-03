"""Execute and recover independent local Siamese training experiments."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import torch
from pydantic import BaseModel, Field
from torch import nn

from dataset_workflow import DatasetWorkspace, Pair, atomic_write, write_json
from models import SiameseBiGRU, SiameseBiLSTM
from preprocessing import TextEncoder


logger = logging.getLogger(__name__)
MODEL_TYPES = {"bilstm": SiameseBiLSTM, "bigru": SiameseBiGRU}
OPTIMIZERS = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam, "SGD": torch.optim.SGD}
CHECKPOINT_VERSION = 1
PATIENCE = 4


class RunConfig(BaseModel):
    model: Literal["bilstm", "bigru"]
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    batch_size: int = Field(default=32, ge=1, le=512, strict=True)
    epochs: int = Field(default=15, ge=1, le=200, strict=True)
    optimizer: Literal["AdamW", "Adam", "SGD"] = "AdamW"
    dropout: float = Field(default=0.3, ge=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1, strict=True)
    device: Literal["cpu", "cuda"] = "cpu"
    split_id: UUID | None = None
    augmentation_id: UUID | None = None


class TrainingConflict(Exception):
    pass


def encode_sets(pairs: Mapping[str, list[Pair]], encoder: TextEncoder) -> dict:
    tokens = {text: encoder.encode(text) for rows in pairs.values() for row in rows
              for text in (row.question, row.answer)}
    return {
        key: (torch.tensor([tokens[row.question] for row in rows], dtype=torch.long),
              torch.tensor([tokens[row.answer] for row in rows], dtype=torch.long),
              torch.tensor([row.label for row in rows], dtype=torch.float32))
        for key, rows in pairs.items()
    }


def measure(model, data, config: RunConfig, *, optimizer=None, epoch: int = 0) -> dict:
    model.train(optimizer is not None)
    count = len(data[2])
    order = (
        torch.randperm(count, generator=torch.Generator().manual_seed(config.seed + epoch))
        if optimizer is not None else torch.arange(count)
    )
    criterion = nn.BCEWithLogitsLoss()
    confusion = torch.zeros(4, dtype=torch.long)
    total_loss = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for indices in order.split(config.batch_size):
            questions, answers, labels = (column[indices].to(config.device) for column in data)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            scores = model(questions, answers)
            loss = criterion(scores, labels)
            if not torch.isfinite(loss):
                raise ValueError("训练出现非有限损失，请检查学习率和训练参数。")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(indices)
            cells = labels.long() * 2 + (scores.detach() >= 0).long()
            confusion += torch.bincount(cells.cpu(), minlength=4)
    tn, fp, fn, tp = confusion.tolist()
    return {
        "loss": total_loss / count, "accuracy": (tn + tp) / count,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]], "sample_count": count,
    }


class ExperimentWorkspace:
    def __init__(self, data: DatasetWorkspace):
        self.data = data
        self.root = data.runtime / "experiments"
        self.lock = Lock()
        self.thread: Thread | None = None
        self.active: str | None = None
        self.cancel = Event()
        self.closing = False

    def folder(self, identifier: UUID | str) -> Path:
        return self.root / str(UUID(str(identifier)))

    def get(self, identifier: UUID | str) -> dict:
        folder = self.folder(identifier)
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        with self.lock:
            if record["status"] in {"running", "preparing"}:
                if self.active != record["id"]:
                    record["status"] = "interrupted"
                elif self.cancel.is_set():
                    record["status"] = "pausing"
        record["can_resume"] = (record["status"] in {"paused", "interrupted", "failed"}
                                and (folder / "latest.pt").is_file())
        return record

    def list(self) -> list[dict]:
        rows = [self.get(path.parent.name) for path in self.root.glob("*/run.json")]
        return sorted(rows, key=lambda item: item["created_at"], reverse=True)

    @staticmethod
    def check_device(config: RunConfig) -> None:
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("当前 PyTorch 环境无可用 CUDA，请使用 CPU。")

    @staticmethod
    def new_record(config: RunConfig) -> dict:
        return {
            "id": str(uuid4()), "config": config.model_dump(mode="json"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "preparing", "epoch": 0, "history": [], "best_epoch": None,
            "best_validation_loss": None, "test": None, "error": None,
            "duration_seconds": 0.0, "resume_count": 0,
        }

    def create(self, record: dict) -> None:
        folder = self.folder(record["id"])
        folder.mkdir(parents=True)
        write_json(folder / "run.json", record)

    def start(self, config: RunConfig) -> dict:
        self.check_device(config)
        pairs = self.data.training_pairs(config.split_id, config.augmentation_id)
        record = self.new_record(config)
        with self.lock:
            self.ensure_idle()
            self.create(record)
            self.launch(record, pairs, None)
        return self.get(record["id"])

    def start_batch(self, configs: tuple[RunConfig, RunConfig]) -> list[dict]:
        first, second = configs
        if {first.model, second.model} != set(MODEL_TYPES):
            raise ValueError("双模型实验必须分别选择 BiLSTM 和 BiGRU。")
        if (first.split_id, first.augmentation_id) != (second.split_id, second.augmentation_id):
            raise ValueError("双模型实验必须使用相同划分和增强数据。")
        for config in configs:
            self.check_device(config)
        pairs = self.data.training_pairs(first.split_id, first.augmentation_id)
        current, waiting = map(self.new_record, configs)
        waiting.update(status="queued", after_run_id=current["id"], queued_inputs_sha256=self.inputs_digest(pairs))
        with self.lock:
            self.ensure_idle()
            self.create(current)
            self.create(waiting)
            self.launch(current, pairs, None)
        return [self.get(record["id"]) for record in (current, waiting)]

    def restore_queue(self) -> None:
        with self.lock:
            self.closing = False
            if self.active is None:
                self.schedule_next()

    def schedule_next(self) -> None:
        if self.closing:
            return
        files = sorted(self.root.glob("*/run.json"), key=lambda file: file.stat().st_mtime)
        for file in files:
            try:
                waiting = json.loads(file.read_text(encoding="utf-8"))
                if waiting["status"] != "queued":
                    continue
                predecessor = json.loads((self.folder(waiting["after_run_id"]) / "run.json").read_text(encoding="utf-8"))
                if predecessor["status"] not in {"completed", "failed"}:
                    continue
            except (OSError, ValueError, KeyError):
                logger.warning("无法读取本机排队记录 %s", file, exc_info=True)
                continue
            try:
                config = RunConfig.model_validate(waiting["config"])
                self.check_device(config)
                pairs = self.data.training_pairs(config.split_id, config.augmentation_id)
                if waiting["queued_inputs_sha256"] != self.inputs_digest(pairs):
                    raise ValueError("排队时的数据或编码发生变化。")
                waiting["status"] = "preparing"
                write_json(file, waiting)
                self.launch(waiting, pairs, None)
                return
            except (OSError, ValueError) as error:
                waiting.update(status="failed", error=str(error)[:500])
                write_json(file, waiting)

    def ensure_idle(self) -> None:
        if self.active is not None:
            raise TrainingConflict("已有本地训练任务，请先等待或暂停。")

    def launch(self, record: dict, pairs: dict, checkpoint: dict | None) -> None:
        self.cancel.clear()
        self.active = record["id"]
        self.thread = Thread(target=self.run, args=(record, pairs, checkpoint), daemon=True)
        self.thread.start()

    def pause(self, identifier: UUID) -> dict:
        with self.lock:
            if self.active != str(identifier):
                raise TrainingConflict("当前任务不在训练中。")
            self.cancel.set()
        return self.get(identifier)

    def inputs_digest(self, pairs: dict) -> str:
        digest = sha256(self.data.digest(pairs).encode())
        for filename in ("config.json", "vocab.json"):
            digest.update((self.data.project / filename).read_bytes())
        return digest.hexdigest()

    def resume(self, identifier: UUID) -> dict:
        record = self.get(identifier)
        if not record["can_resume"]:
            raise TrainingConflict("该任务暂无可恢复的完整检查点。")
        config = RunConfig.model_validate(record["config"])
        self.check_device(config)
        pairs = self.data.training_pairs(config.split_id, config.augmentation_id)
        with self.lock:
            self.ensure_idle()
            checkpoint = torch.load(self.folder(identifier) / "latest.pt", map_location="cpu", weights_only=True)
            if (checkpoint["version"] != CHECKPOINT_VERSION or checkpoint["config"] != record["config"]
                    or checkpoint["inputs_sha256"] != self.inputs_digest(pairs)):
                raise TrainingConflict("检查点版本、配置、词表或数据已变化，无法恢复。")
            record.update(status="preparing", error=None, resume_count=checkpoint["resume_count"] + 1)
            write_json(self.folder(identifier) / "run.json", record)
            self.launch(record, pairs, checkpoint)
        return self.get(identifier)

    def close(self) -> None:
        with self.lock:
            self.closing = True
            self.cancel.set()
            thread = self.thread
        if thread is not None:
            thread.join(timeout=15)

    def run(self, record: dict, pairs: dict, checkpoint: dict | None) -> None:
        folder = self.folder(record["id"])
        try:
            self.train(folder, record, pairs, checkpoint)
        except Exception as error:
            logger.exception("本地实验 %s 失败", record["id"])
            record.update(status="failed", error=str(error)[:500] or type(error).__name__)
            write_json(folder / "run.json", record)
        finally:
            with self.lock:
                self.active = None
                self.schedule_next()

    def train(self, folder: Path, record: dict, pairs: dict, checkpoint: dict | None) -> None:
        config = RunConfig.model_validate(record["config"])
        project = self.data.project
        inputs = self.inputs_digest(pairs)
        record["inputs_sha256"] = inputs
        encoder = TextEncoder.load(project / "config.json", project / "vocab.json")
        datasets = encode_sets(pairs, encoder)
        torch.manual_seed(config.seed)
        model = MODEL_TYPES[config.model](
            encoder.config.vocab_size, encoder.config.embedding_dim, dropout=config.dropout,
        ).to(config.device)
        optimizer = OPTIMIZERS[config.optimizer](model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
        best = None
        stale = 0
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            torch.set_rng_state(checkpoint["cpu_rng"])
            if config.device == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"])
            best, stale = checkpoint["best_weights"], checkpoint["stale_epochs"]
            for key in ("epoch", "history", "best_epoch", "best_validation_loss", "duration_seconds"):
                record[key] = checkpoint[key]

        def save() -> None:
            payload = {
                "version": CHECKPOINT_VERSION, "inputs_sha256": inputs, "config": record["config"],
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if config.device == "cuda" else None,
                "best_weights": best, "stale_epochs": stale,
                **{key: record[key] for key in ("epoch", "history", "best_epoch", "best_validation_loss",
                                                "duration_seconds", "resume_count")},
            }
            atomic_write(folder / "latest.pt", lambda path: torch.save(payload, path))
            write_json(folder / "run.json", record)

        record["status"] = "running"
        save()
        for epoch in range(record["epoch"] + 1, config.epochs + 1):
            if self.cancel.is_set() or stale >= PATIENCE:
                break
            begun = perf_counter()
            training = measure(model, datasets["train"], config, optimizer=optimizer, epoch=epoch)
            validation = measure(model, datasets["val"], config)
            elapsed = perf_counter() - begun
            record["epoch"] = epoch
            record["duration_seconds"] += elapsed
            record["history"].append({"epoch": epoch, "train": training, "validation": validation, "seconds": elapsed})
            if best is None or validation["loss"] < record["best_validation_loss"]:
                best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
                record.update(best_epoch=epoch, best_validation_loss=validation["loss"])
                stale = 0
                atomic_write(folder / "best.pth", lambda path: torch.save(best, path))
            else:
                stale += 1
            save()

        if self.cancel.is_set() and record["epoch"] < config.epochs and stale < PATIENCE:
            record["status"] = "paused"
        else:
            model.load_state_dict(best, strict=True)
            record.update(status="completed", test=measure(model, datasets["test"], config))
        write_json(folder / "run.json", record)
