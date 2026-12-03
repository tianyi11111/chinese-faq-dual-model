"""Read the project FAQ and rank scores against its original record order."""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from collections.abc import Sequence

EXPECTED_FAQ_COUNT = 500
FAQ_FILENAME = "FAQ_清洗_500条.csv"


@dataclass(frozen=True)
class FAQEntry:
    faq_id: str
    question: str
    answer: str
    category: str | None = None


@dataclass(frozen=True)
class FAQMatch:
    entry: FAQEntry
    score: float


def load_faq(path: Path) -> tuple[FAQEntry, ...]:
    entries = []
    seen_ids = set()
    fields = ("faq_id", "question", "answer")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError("FAQ CSV 缺少 faq_id、question 或 answer 字段。")
        for row in reader:
            values = [(row[field] or "").strip() for field in fields]
            if not all(values):
                raise ValueError(f"FAQ CSV 第 {reader.line_num} 行有空编号、问题或答案。")
            category = (row.get("category") or "").strip()
            entry = FAQEntry(*values, category=category or None)
            if entry.faq_id in seen_ids:
                raise ValueError(f"FAQ 编号重复：{entry.faq_id}")
            seen_ids.add(entry.faq_id)
            entries.append(entry)
    if len(entries) != EXPECTED_FAQ_COUNT:
        raise ValueError(f"应读取 {EXPECTED_FAQ_COUNT} 条 FAQ，实际读取 {len(entries)} 条。")
    return tuple(entries)


def rank_answers(
    entries: Sequence[FAQEntry], scores: Sequence[float], top_k: int
) -> tuple[FAQMatch, ...]:
    if len(entries) != len(scores) or not all(isfinite(score) for score in scores):
        raise ValueError("模型匹配分数数量或数值无效。")
    if not 1 <= top_k <= len(entries):
        raise ValueError("Top-K 必须介于 1 和 FAQ 数量之间。")
    ranked = sorted(zip(entries, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return tuple(FAQMatch(entry, score) for entry, score in ranked[:top_k])
