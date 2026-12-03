"""Clean and archive user-selected FAQ and Quora files in the local workspace."""

import csv
import io
import posixpath
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Literal
from unicodedata import normalize
from uuid import uuid4
from xml.etree import ElementTree as XML
from zipfile import BadZipFile, ZipFile

from dataset_workflow import write_json


ImportSource = Literal["faq", "quora"]
MAX_IMPORT_BYTES = 128 * 1024**2
FAQ_FIELDS = ("faq_id", "question", "answer")
QUORA_FIELDS = ("question1", "question2", "is_duplicate")
ALIASES = {
    "faq_id": ("编号", "faq编号", "id"), "question": ("问题", "标准问题"),
    "answer": ("答案", "标准答案"), "question1": ("问题1", "question_1"),
    "question2": ("问题2", "question_2"), "is_duplicate": ("label", "标签"),
}
ISSUE_FIELDS = ("line", "identifier", "reason", "text1", "text2")
PREVIEW_ISSUES = 100


def key(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 100 else text[:100] + "…"


def excel_rows(contents: bytes):
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    try:
        with ZipFile(io.BytesIO(contents)) as archive:
            def read(name):
                if archive.getinfo(name).file_size > MAX_IMPORT_BYTES:
                    raise ValueError("Excel 工作簿解压后的单个部分过大。")
                item = archive.read(name)
                if b"<!DOCTYPE" in item.upper() or b"<!ENTITY" in item.upper():
                    raise ValueError("Excel XML 含不受支持的声明。")
                return XML.fromstring(item)

            book = read("xl/workbook.xml")
            sheet = book.find(f"./{namespace}sheets/{namespace}sheet")
            if sheet is None:
                raise ValueError("Excel 工作簿没有工作表。")
            rels = read("xl/_rels/workbook.xml.rels")
            target = next((node.get("Target") for node in rels
                           if node.get("Id") == sheet.get(rel_id) and node.get("TargetMode") != "External"), None)
            if not target:
                raise ValueError("找不到可读取的本机工作表。")
            location = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "xl/" + target)
            if not location.startswith("xl/"):
                raise ValueError("工作表路径无效。")
            strings = []
            if "xl/sharedStrings.xml" in archive.namelist():
                strings = ["".join(node.itertext()) for node in read("xl/sharedStrings.xml")]
            document = read(location)
    except (BadZipFile, KeyError, XML.ParseError, RuntimeError) as error:
        raise ValueError("Excel 文件无法解析，请提供有效的 .xlsx 工作簿。") from error

    for position, row in enumerate(document.findall(f".//{namespace}sheetData/{namespace}row"), 1):
        values = []
        for cell in row.findall(f"{namespace}c"):
            match = re.match(r"^([A-Z]{1,3})[0-9]+$", cell.get("r", ""))
            if match is None:
                raise ValueError("Excel 单元格坐标无效。")
            offset = 0
            for character in match[1]:
                offset = offset * 26 + ord(character) - ord("A") + 1
            if offset > 16384:
                raise ValueError("Excel 列号超过合法范围。")
            values.extend([""] * max(0, offset - len(values)))
            value = cell.findtext(f"{namespace}v", default="")
            cell_type = cell.get("t")
            if cell_type == "s":
                if not value.isdecimal() or int(value) >= len(strings):
                    raise ValueError("Excel 共享文本索引无效。")
                value = strings[int(value)]
            elif cell_type == "inlineStr":
                value = "".join(node.text or "" for node in cell.iter(f"{namespace}t"))
            elif cell_type == "e" or (cell.find(f"{namespace}f") is not None and not value):
                value = "\ufffd"
            values[offset - 1] = value
        yield int(row.get("r", position)), values


def resolve_columns(columns, source: ImportSource, mapping: dict[str, str]):
    required = FAQ_FIELDS if source == "faq" else QUORA_FIELDS
    if any(field not in required for field in mapping):
        raise ValueError("映射包含未知的目标字段。")
    normalized = [key(name) for name in columns]
    if not columns or "" in normalized or len(set(normalized)) != len(columns):
        raise ValueError("文件标题含空字段或重复字段。")
    indexes = []
    for name in required:
        options = (mapping[name],) if name in mapping else (name, *ALIASES[name])
        index = next((normalized.index(key(option)) for option in options if key(option) in normalized), None)
        if index is None:
            raise ValueError(f"无法映射 {name}。检测到的列：{'、'.join(columns)}")
        indexes.append(index)
    if len(set(indexes)) != len(required):
        raise ValueError("多个目标字段映射到了同一列。")
    output = list(columns)
    for name, index in zip(required, indexes, strict=True):
        output[index] = name
    if len({key(name) for name in output}) != len(output):
        raise ValueError("映射后产生重名字段，请调整映射。")
    return indexes, output


def csv_rows(parser):
    while True:
        line = parser.line_num + 1
        row = next(parser, None)
        if row is None:
            return
        yield line, row


def reader_for(contents: bytes, source: ImportSource, mapping: dict[str, str]):
    if not contents or len(contents) > MAX_IMPORT_BYTES:
        raise ValueError("请选择非空文件，大小上限为 128 MiB。")
    if contents.startswith(b"PK\x03\x04"):
        rows = excel_rows(contents)
        _, header = next(rows, (1, []))
        columns = [name.strip() for name in header]
        indexes, output = resolve_columns(columns, source, mapping)
        return rows, columns, indexes, output, "Excel", "xlsx"
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = contents.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("文件编码无效，请使用 UTF-8 或 GB18030。")

    delimiters = (",", "\t") if source == "quora" else (",",)
    errors = []
    for delimiter in delimiters:
        rows = csv_rows(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True))
        try:
            _, header = next(rows, (1, []))
            columns = [name.strip() for name in header]
            indexes, output = resolve_columns(columns, source, mapping)
            return rows, columns, indexes, output, encoding, "tsv" if delimiter == "\t" else "csv"
        except (csv.Error, ValueError) as error:
            errors.append(str(error))
    raise ValueError(max(errors, key=len))


def write_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def process_import(runtime: Path, source: ImportSource, contents: bytes, *, save: bool, mapping=None) -> dict:
    try:
        return clean_import(runtime, source, contents, save=save, mapping=mapping or {})
    except csv.Error as error:
        raise ValueError(f"分隔符或引号格式异常，请修复源文件后重试。{error}") from error


def clean_import(runtime: Path, source: ImportSource, contents: bytes, *, save: bool, mapping: dict) -> dict:
    reader, columns, indexes, output_columns, encoding, kind = reader_for(contents, source, mapping)
    id_index = next((index for index, name in enumerate(columns) if key(name) in {"id", "qid1"}), None)
    counts = Counter()
    accepted = {}
    seen_ids = set()
    conflicted = set()
    issues = []
    raw_preview = []
    rows = 0

    def report(line, identifier, reasons, texts):
        issues.append([line, identifier, "、".join(reasons), *(snippet(text) for text in texts)])

    for line, row in reader:
        if not row:
            continue
        rows += 1
        cleaned = [cell.strip() for cell in row]
        if kind == "xlsx":
            cleaned.extend([""] * max(0, len(columns) - len(cleaned)))
        fields = [cleaned[i] if i < len(cleaned) else "" for i in indexes]
        if len(raw_preview) < 10:
            raw_preview.append([snippet(row[i]) if i < len(row) else "" for i in indexes])
        if source == "faq":
            identifier, question, answer = fields
            texts = (question, answer)
            unique = (key(question), key(answer))
        else:
            first, second, label = fields
            texts = (first, second)
            identifier = cleaned[id_index] if id_index is not None and id_index < len(cleaned) else ""
            unique = tuple(sorted(map(key, texts)))

        reasons = []
        if len(cleaned) != len(columns):
            reasons.append("列数不符")
        elif any("\x00" in cell or "\ufffd" in cell for cell in cleaned):
            reasons.append("包含异常字符")
        if source == "quora" and all(fields) and (label not in {"0", "1"} or (label == "0" and unique[0] == unique[1])):
            reasons.append("标签异常")
        counts["anomalies"] += bool(reasons)
        if not all(fields):
            counts["empty"] += 1
            reasons.append("必填字段为空")
        if source == "faq" and identifier and key(identifier) in seen_ids:
            counts["duplicate_ids"] += 1
            reasons.append("重复 FAQ 编号")

        if all(fields) and (unique in accepted or unique in conflicted):
            counts["duplicate_pairs"] += 1
            if source == "quora" and not reasons and (
                unique in conflicted or accepted[unique][3] != label
            ):
                counts["label_conflicts"] += 1
                if unique in accepted:
                    old_row, old_line, old_id, _ = accepted.pop(unique)
                    report(old_line, old_id, ["重复问题对的标签冲突"], [old_row[i] for i in indexes[:2]])
                conflicted.add(unique)
                reasons.append("重复问题对的标签冲突")
            else:
                reasons.append("重复问答" if source == "faq" else "重复问题对")
        if reasons:
            report(line, identifier, reasons, texts)
        else:
            accepted[unique] = (cleaned, line, identifier, fields[-1] if source == "quora" else None)
            if source == "faq":
                seen_ids.add(key(identifier))

    cleaned_count = len(accepted)
    stats = {name: counts[name] for name in ("empty", "duplicate_ids", "duplicate_pairs", "anomalies", "label_conflicts")}
    if source == "quora":
        labels = Counter(record[3] for record in accepted.values())
        stats.update(positive=labels["1"], negative=labels["0"])
    issues.sort(key=lambda row: row[0])
    preview = []
    for record in accepted.values():
        preview.append([snippet(record[0][i]) for i in indexes])
        if len(preview) == 10:
            break
    result = {
        "id": None, "location": None, "source": source, "columns": columns,
        "encoding": encoding, "format": kind, "mapping": {
            output_columns[index]: columns[index] for index in indexes
        },
        "rows": rows, "kept": cleaned_count, "excluded": rows - cleaned_count,
        "counts": stats, "issues": issues[:PREVIEW_ISSUES], "preview": preview, "raw_preview": raw_preview,
    }
    if save and accepted:
        ident = str(uuid4())
        location = Path("imports") / source / ident
        folder = runtime / location
        folder.mkdir(parents=True)
        write_csv(folder / "cleaned.csv", output_columns, (item[0] for item in accepted.values()))
        write_csv(folder / "issues.csv", ISSUE_FIELDS, issues)
        result.update(id=ident, location=(Path("runtime") / location).as_posix())
        write_json(folder / "manifest.json", {
            **{name: value for name, value in result.items() if name not in {"issues", "preview", "raw_preview"}},
            "source_sha256": sha256(contents).hexdigest(),
        })
    return result
