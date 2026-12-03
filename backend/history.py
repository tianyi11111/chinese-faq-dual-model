"""Store local question results in SQLite without re-running inference to read them."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from .management_schemas import HistoryDetail, HistoryItem, HistoryStatus, Page
from .schemas import SearchDecision, SearchResponse


class HistoryStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL").fetchone()
            connection.execute("""
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY,
                    asked_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    recommended_faq_id TEXT,
                    top_faq_id TEXT,
                    latency_ms REAL NOT NULL,
                    result_json TEXT NOT NULL
                )
            """)

    def add(self, result: SearchResponse, asked_at: datetime, latency_ms: float) -> int:
        with self._connection() as connection:
            row = connection.execute("""
                INSERT INTO query_history
                    (asked_at, question, decision, recommended_faq_id, top_faq_id, latency_ms, result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                asked_at.isoformat(), result.question, result.confidence.decision,
                result.recommendation.faq_id if result.recommendation else None,
                result.best_match.faq_id if result.best_match else None,
                latency_ms, result.model_dump_json(),
            ))
            return row.lastrowid

    def status(self) -> HistoryStatus:
        with self._connection() as connection:
            row = connection.execute("""
                SELECT COUNT(*) AS total, MAX(asked_at) AS last_asked_at FROM query_history
            """).fetchone()
        return HistoryStatus(status="ready", **dict(row))

    def list(self, page: int, page_size: int, keyword: str, decision: SearchDecision | None) -> Page[HistoryItem]:
        where = """
            WHERE (:decision IS NULL OR decision = :decision)
            AND (:keyword = '' OR instr(lower(question), lower(:keyword)) > 0)
        """
        values = {"decision": decision, "keyword": keyword, "limit": page_size, "offset": (page - 1) * page_size}
        with self._connection() as connection:
            # Count and rows use a single read snapshot when searches commit concurrently.
            connection.execute("BEGIN")
            total = connection.execute(f"SELECT COUNT(*) FROM query_history {where}", values).fetchone()[0]
            rows = connection.execute(f"""
                SELECT id, asked_at, question, decision, recommended_faq_id, top_faq_id, latency_ms
                FROM query_history {where}
                ORDER BY id DESC
                LIMIT :limit OFFSET :offset
            """, values).fetchall()
        return Page[HistoryItem](
            items=[HistoryItem.model_validate(dict(row)) for row in rows],
            total=total, page=page, page_size=page_size,
        )

    def get(self, history_id: int) -> HistoryDetail | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM query_history WHERE id = ?", (history_id,)).fetchone()
        if row is None:
            return None
        values = dict(row)
        return HistoryDetail(result=SearchResponse.model_validate_json(values.pop("result_json")), **values)
