"""Read the training artifacts from the exported Chinese FAQ project."""

import ast
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from random import Random

from faq import FAQ_FILENAME, FAQEntry, load_faq


PROJECT = Path(__file__).resolve().parent
NOTEBOOK = Path("originals/FAQ_Siamese_模型重新训练.ipynb")
TRAINING_METADATA = Path("training_metadata.json")
SPLITS = {"train": "训练集", "val": "验证集", "test": "测试集"}
MODELS = {"bilstm": "Siamese BiLSTM", "bigru": "Siamese BiGRU"}
MODEL_COLORS = {"bilstm": "#2458b5", "bigru": "#4e627f"}
SETTINGS = {"learning_rate": "学习率", "batch_size": "批大小", "epochs": "计划轮数"}


@dataclass(frozen=True)
class PairSplit:
    path: Path
    positive_count: int
    negative_count: int
    faq_ids: tuple[str, ...]
    negative_examples: dict[str, str]


@dataclass
class Experiment:
    key: str
    settings: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    test: dict = field(default_factory=dict)
    checkpoint: dict = field(default_factory=dict)

    @property
    def history_path(self) -> Path:
        return Path(f"models/{self.key}_training_history.json")

    @property
    def test_path(self) -> Path:
        return Path(f"models/{self.key}_test_results.json")

    @property
    def checkpoint_path(self) -> Path:
        return Path(f"models/best_siamese_{self.key}.pth")

    @property
    def epochs(self) -> int:
        return max(map(len, self.history.values()), default=0)

    def best(self, metric: str, *, lowest: bool = False) -> tuple[int, float] | None:
        observed = [(epoch, value) for epoch, value in enumerate(self.history.get(metric, []), 1)
                    if value is not None]
        return (min if lowest else max)(observed, key=lambda point: point[1]) if observed else None


@dataclass
class TrainingArtifacts:
    faqs: tuple[FAQEntry, ...]
    quality: dict[str, int]
    splits: dict[str, PairSplit]
    split_seed: int | None
    experiments: dict[str, Experiment]
    max_len: int | None
    errors: list[str]

    @property
    def membership(self) -> dict[str, str]:
        entries = [(faq_id, key) for key, split in self.splits.items() for faq_id in split.faq_ids]
        counts = Counter(faq_id for faq_id, _ in entries)
        return {faq_id: key for faq_id, key in entries if counts[faq_id] == 1}


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError("应为 JSON 对象")
    return result


def read_rows(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"缺少字段 {'、'.join(fields)}")
        return [{field: (row[field] or "").strip() for field in fields} for row in reader]


def inspect_faq_rows(path: Path) -> dict[str, int]:
    rows = read_rows(path, ("faq_id", "question", "answer"))
    return {
        "rows": len(rows),
        "empty": sum(not all(row.values()) for row in rows),
        "duplicates": len(rows) - len({(row["question"], row["answer"]) for row in rows}),
        "duplicate_ids": len(rows) - len({row["faq_id"] for row in rows}),
    }


def read_split(path: Path, faqs: tuple[FAQEntry, ...]) -> PairSplit:
    rows = read_rows(path, ("question", "answer", "label"))
    counts = Counter(row["label"] for row in rows)
    if counts.keys() - {"0", "1"}:
        raise ValueError("配对标签应为 0 或 1")
    exact = {(entry.question, entry.answer): entry.faq_id for entry in faqs}
    questions: dict[str, list[str]] = {}
    for entry in faqs:
        questions.setdefault(entry.question, []).append(entry.faq_id)
    positive_ids = [exact.get((row["question"], row["answer"])) for row in rows if row["label"] == "1"]
    ids = tuple(sorted({faq_id for faq_id in positive_ids if faq_id is not None}))
    if faqs and (None in positive_ids or len(ids) != counts["1"]):
        raise ValueError("无法将正样本一一对应到原始 FAQ 编号")
    examples = {}
    member_ids = set(ids)
    for row in rows:
        matching = member_ids.intersection(questions.get(row["question"], ()))
        if row["label"] == "0" and len(matching) == 1:
            examples[next(iter(matching))] = row["answer"]
    return PairSplit(Path("processed") / path.name, counts["1"], counts["0"], ids, examples)


def notebook_settings(book: dict) -> tuple[dict[str, dict], int | None]:
    def cell(index: int) -> ast.Module:
        contents = book["cells"][index - 1]["source"]
        return ast.parse("".join(contents))

    def constants(tree: ast.Module) -> dict:
        return {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)
        }

    train, bilstm, bigru = (constants(cell(index)) for index in (9, 12, 21))
    seeds = {
        keyword.value.value
        for call in ast.walk(cell(5))
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        and call.func.id == "train_test_split"
        for keyword in call.keywords
        if keyword.arg == "random_state" and isinstance(keyword.value, ast.Constant)
    }
    shared = {"learning_rate": bilstm.get("LEARNING_RATE"), "batch_size": train.get("BATCH_SIZE")}
    return {
        "bilstm": {**shared, "epochs": bilstm.get("EPOCHS")},
        "bigru": {**shared, "epochs": bigru.get("EPOCHS_BIGRU")},
    }, next(iter(seeds)) if len(seeds) == 1 else None


def read_training_metadata(path: Path) -> tuple[dict[str, dict], int]:
    payload = read_json(path)
    settings, seed = payload["settings"], payload["split_seed"]
    if (not isinstance(settings, dict) or any(not isinstance(item, dict) for item in settings.values())
            or type(seed) is not int):
        raise ValueError("训练参数或划分随机种子无效")
    return settings, seed


def read_history(path: Path) -> dict:
    payload = read_json(path)
    metrics = {}
    for name, fields in {
        "train_acc": ("train_accuracy", "train_acc"),
        "val_acc": ("val_accuracy", "val_acc", "accuracy"),
        "val_precision": ("val_precision", "precision"),
        "val_recall": ("val_recall", "recall"),
        "val_f1": ("val_f1", "f1"),
        "train_loss": ("train_loss",),
        "val_loss": ("val_loss",),
    }.items():
        points = next((payload[key] for key in fields if key in payload), [])
        if not isinstance(points, list):
            raise ValueError(f"{name} 应为逐轮列表")
        if any(value is not None and (type(value) not in (float, int) or not isfinite(value))
               for value in points):
            raise ValueError(f"{name} 包含无效数值")
        metrics[name] = points
    return metrics


def checkpoint_metadata(path: Path) -> dict:
    # The meta device exposes tensor dimensions without creating a model or retaining weights.
    import torch

    payload = torch.load(path, map_location="meta", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("无法识别检查点格式")
    weights = payload.get("model_state_dict", payload)
    if not isinstance(weights, dict) or "embedding.weight" not in weights:
        raise ValueError("缺少 FAQ Siamese 权重字段")
    shapes = {name: tuple(value.shape) for name, value in weights.items()
              if isinstance(value, torch.Tensor)}
    recurrent = [name for name in shapes if re.fullmatch(r"encoder\.weight_hh_l\d+", name)]
    first_hidden = shapes.get("encoder.weight_hh_l0", (None, None))[1]
    optimizer = isinstance(payload.get("optimizer_state_dict"), dict)
    epoch = payload.get("epoch")
    return {
        "params": sum(value.numel() for value in weights.values() if isinstance(value, torch.Tensor)),
        "vocabulary": shapes["embedding.weight"][0],
        "embedding": shapes["embedding.weight"][1],
        "hidden": first_hidden,
        "layers": len(recurrent) if recurrent else None,
        "directions": 2 if any(key.endswith("_reverse") for key in shapes) else 1,
        "classifier": shapes.get("classifier.0.weight"),
        "epoch": epoch if type(epoch) is int and epoch >= 0 else None,
        "optimizer": optimizer,
    }


def load_training_artifacts(root: Path = PROJECT) -> TrainingArtifacts:
    errors = []

    def read(relative: Path, loader, default):
        try:
            return loader(root / relative)
        except FileNotFoundError:
            errors.append(f"{relative.as_posix()} 缺失")
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, SyntaxError,
                UnpicklingError, EOFError, csv.Error) as error:
            errors.append(f"{relative.as_posix()} 读取失败（{type(error).__name__}）")
        return default

    faq_source = Path("data") / FAQ_FILENAME
    faqs = read(faq_source, load_faq, ())
    quality = read(faq_source, inspect_faq_rows, {})
    splits = {}
    for key in SPLITS:
        source = Path("processed") / f"{key}_pairs.csv"
        split = read(source, lambda path: read_split(path, faqs), None)
        if split:
            splits[key] = split
    memberships = [faq_id for split in splits.values() for faq_id in split.faq_ids]
    if len(memberships) != len(set(memberships)):
        errors.append("历史配对中存在跨集合 FAQ 编号，划分归属待核对")

    if (root / NOTEBOOK).is_file():
        settings, seed = read(NOTEBOOK, lambda path: notebook_settings(read_json(path)), ({}, None))
    else:
        settings, seed = read(TRAINING_METADATA, read_training_metadata, ({}, None))
    configuration = read(Path("config.json"), read_json, {})
    experiments = {}
    for key in MODELS:
        experiment = Experiment(key, settings.get(key, {}))
        experiment.history = read(experiment.history_path, read_history, {})
        experiment.test = read(experiment.test_path, read_json, {})
        experiment.checkpoint = read(experiment.checkpoint_path, checkpoint_metadata, {})
        experiments[key] = experiment
    return TrainingArtifacts(faqs, quality, splits, seed, experiments, configuration.get("max_len"), errors)


def bounded_integer(value, minimum: int, maximum: int, label: str) -> int:
    if type(value) not in (int, float) or not isfinite(value) or not minimum <= value <= maximum or int(value) != value:
        raise ValueError(f"{label}需要是 {minimum} 到 {maximum} 之间的整数。")
    return int(value)


def preview_split(faqs: tuple[FAQEntry, ...], ratios: tuple, seed) -> list[list]:
    percentages = [bounded_integer(value, 1, 98, "划分比例") for value in ratios]
    if sum(percentages) != 100:
        raise ValueError("训练、验证与测试比例之和需要等于 100%。")
    seed = bounded_integer(seed, 0, 2**32 - 1, "随机种子")
    if not faqs:
        raise ValueError("FAQ 数据不可用，暂时无法预览划分。")
    ids = sorted({entry.faq_id for entry in faqs})
    Random(seed).shuffle(ids)
    allocations = [divmod(len(ids) * rate, 100) for rate in percentages]
    counts = [count for count, _ in allocations]
    for index in sorted(range(3), key=lambda index: -allocations[index][1])[:len(ids) - sum(counts)]:
        counts[index] += 1
    rows = []
    offset = 0
    for key, rate, count in zip(SPLITS, percentages, counts, strict=True):
        rows.append([SPLITS[key], f"{rate}%", count, "、".join(ids[offset:offset + min(3, count)])])
        offset += count
    return rows


def validate_training_settings(learning_rate: str, batch_size, epochs) -> dict:
    try:
        rate = Decimal((learning_rate or "").strip())
        if not rate.is_finite() or rate <= 0 or not 0 < float(rate) < float("inf"):
            raise ValueError
    except (InvalidOperation, OverflowError, ValueError):
        raise ValueError("学习率需为可表示的有限正数，例如 0.001 或 1e-3。") from None
    return {
        "learning_rate": str(rate),
        "batch_size": bounded_integer(batch_size, 1, 2**31 - 1, "批大小"),
        "epochs": bounded_integer(epochs, 1, 2**31 - 1, "训练轮数"),
    }
