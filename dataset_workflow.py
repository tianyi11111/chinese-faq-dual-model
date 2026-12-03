"""Local datasets, stratified FAQ splits and conservative question augmentation."""

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import sleep
from uuid import UUID, uuid4

import jieba

from faq import FAQ_FILENAME, load_faq
from retrieval import normalize_text
from training_data import SPLITS


def atomic_write(path: Path, writer) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        writer(temporary)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(0.025)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    atomic_write(path, lambda target: target.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    ))


@dataclass(frozen=True)
class Pair:
    question: str
    answer: str
    label: int


def read_pairs(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not {"question", "answer", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} 缺少 question、answer 或 label。")
        pairs = []
        for row in reader:
            question, answer, label = (row[key] for key in ("question", "answer", "label"))
            if not question or not answer or label not in {"0", "1"}:
                raise ValueError(f"{path.name} 含空文本或非二元标签。")
            pairs.append(Pair(question, answer, int(label)))
        if {row.label for row in pairs} != {0, 1}:
            raise ValueError(f"{path.name} 须包含正样本和负样本。")
    return pairs


def write_pairs(path: Path, rows: list[Pair]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("question", "answer", "label"))
        writer.writerows((row.question, row.answer, row.label) for row in rows)


def balanced_split(faqs, ratios: tuple[int, int, int], seed: int):
    if sum(ratios) != 100:
        raise ValueError("训练、验证和测试比例之和必须为 100%。")
    groups = defaultdict(list)
    for entry in faqs:
        groups[normalize_text(entry.question)].append(entry)

    rng = Random(seed)
    clusters = list(groups.values())
    rng.shuffle(clusters)
    clusters.sort(key=len, reverse=True)
    targets = [len(faqs) * ratio / 100 for ratio in ratios]
    sizes = [0] * len(targets)
    assigned = [[] for _ in targets]
    for cluster in clusters:
        index = max(range(len(targets)), key=lambda i: (targets[i] - sizes[i], -i))
        assigned[index].extend(cluster)
        sizes[index] += len(cluster)

    report, pairs = [], {}
    answer_keys = {entry.faq_id: normalize_text(entry.answer) for entry in faqs}
    answers = {key: {answer_keys[entry.faq_id] for entry in items} for key, items in groups.items()}
    for key, entries in zip(SPLITS, assigned, strict=True):
        rows = []
        for entry in entries:
            valid = [item for item in entries
                     if answer_keys[item.faq_id] not in answers[normalize_text(entry.question)]]
            if not valid:
                raise ValueError(f"{SPLITS[key]}缺少可核对的集合内负样本，请调整比例。")
            rows.extend((Pair(entry.question, entry.answer, 1), Pair(entry.question, rng.choice(valid).answer, 0)))
        rng.shuffle(rows)
        pairs[key] = rows
        report.append({"split": key, "faq_count": len(entries), "positive": len(entries),
                       "negative": len(entries), "faq_ids": [item.faq_id for item in entries]})
    return report, pairs


def check_isolation(pairs: dict[str, list[Pair]]) -> None:
    seen = set()
    for rows in pairs.values():
        questions = {normalize_text(row.question) for row in rows}
        if seen.intersection(questions):
            raise ValueError("数据中有相同问题跨集合，无法用于独立评估。")
        seen.update(questions)


SYNONYMS = {
    "有什么区别": "有何不同", "有什么不同": "有何区别", "怎么办理": "如何办理",
    "怎么申请": "如何申请", "如何申请": "怎样申请", "是否可以": "能否",
    "需要哪些材料": "需要准备什么材料", "是什么意思": "指的是什么",
}
KEYWORD_ALIASES = {"社保": "社会保险", "社会保障卡": "社保卡"}


def augment_questions(pairs: dict[str, list[Pair]], originals, count: int, seed: int, style: str):
    occupied = {normalize_text(row.question) for rows in pairs.values() for row in rows}
    positives = [row for row in pairs["train"] if row.label == 1]
    rng = Random(seed)
    rng.shuffle(positives)
    additions, examples = [], []
    for row in positives:
        original = originals.get((row.question.strip(), row.answer.strip()))
        if original is None:
            continue
        options = []
        if style in {"synonym", "mixed"}:
            options.extend((row.question.replace(old, new, 1), "同义表达")
                           for old, new in SYNONYMS.items() if old in row.question)
        if style in {"keyword", "mixed"}:
            options.extend((row.question.replace(old, new, 1), "关键词别名")
                           for old, new in KEYWORD_ALIASES.items() if old in row.question)
        if style in {"perturb", "mixed", "polite"} and not normalize_text(row.question).startswith(("请问", "您好", "我想问")):
            if style == "polite":
                options.append(("请问，" + row.question, "礼貌措辞"))
            else:
                options.append((rng.choice(("请问，", "我想问一下，")) + row.question.translate(
                    str.maketrans({"?": "？", ",": "，"})), "语气与标点扰动"))
        candidate = next(((question, method) for question, method in options
                          if normalize_text(question) not in occupied), None)
        if candidate is None:
            continue
        question, method = candidate
        occupied.add(normalize_text(question))
        additions.append(Pair(question, row.answer, 1))
        examples.append({"faq_id": original.faq_id, "before": original.question, "after": question,
                         "answer": original.answer, "method": method})
        if len(additions) == count:
            break
    if not additions:
        raise ValueError("没有符合安全规则的正样本可以增强。")
    return additions, examples


class DatasetWorkspace:
    def __init__(self, project: Path, runtime: Path):
        self.project = project
        self.runtime = runtime

    def source(self, split_id: UUID | None) -> dict[str, list[Pair]]:
        if split_id is None:
            folder = self.project / "processed"
        else:
            folder = self.runtime / "splits" / str(split_id)
            if not (folder / "manifest.json").is_file():
                raise FileNotFoundError("未找到已保存的数据划分。")
        pairs = {key: read_pairs(folder / f"{key}_pairs.csv") for key in SPLITS}
        check_isolation(pairs)
        return pairs

    def split(self, ratios: tuple[int, int, int], seed: int, *, save: bool) -> dict:
        source = self.project / "data" / FAQ_FILENAME
        report, pairs = balanced_split(load_faq(source), ratios, seed)
        check_isolation(pairs)
        info = {"id": None, "seed": seed, "ratios": ratios, "sets": report}
        if save:
            ident = str(uuid4())
            folder = self.runtime / "splits" / ident
            folder.mkdir(parents=True)
            for name, rows in pairs.items():
                write_pairs(folder / f"{name}_pairs.csv", rows)
            info["id"] = ident
            write_json(folder / "manifest.json", info)
        return info

    def augment(self, split_id: UUID | None, count: int, seed: int, *, save: bool, style: str = "polite") -> dict:
        pairs = self.source(split_id)
        originals = {(entry.question, entry.answer): entry for entry in load_faq(self.project / "data" / FAQ_FILENAME)}
        additions, examples = augment_questions(pairs, originals, count, seed, style)
        before = Counter(row.label for row in pairs["train"])
        info = {"id": None, "split_id": str(split_id) if split_id else None, "seed": seed,
                "before": len(pairs["train"]), "after": len(pairs["train"]) + len(additions),
                "positive_after": before[1] + len(additions), "negative_after": before[0],
                "added": len(additions), "requested": count, "style": style, "examples": examples}
        if save:
            ident = str(uuid4())
            folder = self.runtime / "augmentations" / ident
            folder.mkdir(parents=True)
            write_pairs(folder / "train_pairs.csv", pairs["train"] + additions)
            with (folder / "augmented_questions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("faq_id", "before", "after", "answer", "method"))
                writer.writeheader()
                writer.writerows(examples)
            info["id"] = ident
            info["source_sha256"] = self.digest(pairs)
            write_json(folder / "manifest.json", info)
        return info

    def training_pairs(self, split_id: UUID | None, augmentation_id: UUID | None) -> dict[str, list[Pair]]:
        pairs = self.source(split_id)
        if augmentation_id:
            folder = self.runtime / "augmentations" / str(augmentation_id)
            info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if info["split_id"] != (str(split_id) if split_id else None) or info["source_sha256"] != self.digest(pairs):
                raise ValueError("增强文件与当前数据划分不一致。")
            pairs["train"] = read_pairs(folder / "train_pairs.csv")
            check_isolation(pairs)
        return pairs

    @staticmethod
    def digest(pairs: dict[str, list[Pair]]) -> str:
        data = {key: [(row.question, row.answer, row.label) for row in rows] for key, rows in pairs.items()}
        return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def statistics(self) -> dict:
        faqs = load_faq(self.project / "data" / FAQ_FILENAME)
        counts = Counter(row.label for rows in self.source(None).values() for row in rows)
        frequencies = Counter(token for entry in faqs for token in jieba.cut(entry.question)
                              if len(token.strip()) >= 2 and any(character.isalnum() for character in token))
        lengths = {}
        for field, width in (("question", 20), ("answer", 100)):
            sizes = [len(getattr(entry, field)) for entry in faqs]
            bins = Counter(size // width * width for size in sizes)
            lengths[field] = {"min": min(sizes), "max": max(sizes), "mean": sum(sizes) / len(sizes),
                              "distribution": sorted(bins.items())}
        return {"cleaned_faq": len(faqs), "before_cleaning": None,
                "positive": counts[1], "negative": counts[0],
                "question_length": lengths["question"], "answer_length": lengths["answer"],
                "frequencies": frequencies.most_common(15)}
