"""로컬 SQLite 저장소 — 실행 이력 보관.

완전 오프라인이므로 외부 DB 를 쓰지 않는다. 실행 이력을 남기는 이유는 두 가지다.

1. 소프트웨어 저작권 등록·감사에서 "어떤 입력에 어떤 근거로 무엇을 출력했는지" 를
   되짚을 수 있어야 한다.
2. 사용자가 슬라이더를 움직이며 탐색한 결과를 다시 불러올 수 있어야 한다.

저장하는 것은 입력·출력·근거 전문이며, 원본 처방 데이터를 복제하지는 않는다.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

__all__ = ["DEFAULT_DB_PATH", "RunStore"]

#: 기본 DB 경로. ``data/`` 는 .gitignore 대상이라 커밋되지 않는다.
DEFAULT_DB_PATH = os.path.join("data", "runs.sqlite")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT    NOT NULL,
    subject    TEXT    NOT NULL,
    created_at TEXT    NOT NULL,
    summary    TEXT    NOT NULL,
    request    TEXT    NOT NULL,
    response   TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_kind    ON runs(kind);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
"""


@dataclass(frozen=True)
class RunRecord:
    """저장된 실행 1 건."""

    id: int
    kind: str
    subject: str
    created_at: str
    summary: str


class RunStore:
    """실행 이력 SQLite 저장소.

    스레드 안전을 위해 호출마다 연결을 열고 닫는다 — FastAPI 가 워커 스레드에서
    핸들러를 돌리므로 연결을 재사용하면 ``check_same_thread`` 문제가 생긴다.
    """

    def __init__(self, path: str = DEFAULT_DB_PATH):
        """DB 파일을 열고 스키마를 보장한다."""
        self.path = path
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    def save(self, kind: str, subject: str, summary: str,
             request: Dict[str, Any], response: Dict[str, Any]) -> int:
        """실행 1 건을 저장하고 ID 를 돌려준다."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(sqlite3.connect(self.path)) as conn:
            cur = conn.execute(
                "INSERT INTO runs (kind, subject, created_at, summary, request, response)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (kind, subject, now, summary,
                 json.dumps(request, ensure_ascii=False, default=str),
                 json.dumps(response, ensure_ascii=False, default=str)))
            conn.commit()
            return int(cur.lastrowid)

    def list(self, kind: Optional[str] = None, limit: int = 50) -> List[RunRecord]:
        """최근 실행 이력을 돌려준다."""
        sql = "SELECT id, kind, subject, created_at, summary FROM runs"
        params: List[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with closing(sqlite3.connect(self.path)) as conn:
            return [RunRecord(*row) for row in conn.execute(sql, params)]

    def get(self, run_id: int) -> Optional[Dict[str, Any]]:
        """실행 1 건의 입력·출력 전문을 돌려준다."""
        with closing(sqlite3.connect(self.path)) as conn:
            row = conn.execute(
                "SELECT id, kind, subject, created_at, summary, request, response"
                " FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return {"id": row[0], "kind": row[1], "subject": row[2], "created_at": row[3],
                "summary": row[4], "request": json.loads(row[5]),
                "response": json.loads(row[6])}

    def clear(self) -> None:
        """전체 삭제 (테스트용)."""
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("DELETE FROM runs")
            conn.commit()
