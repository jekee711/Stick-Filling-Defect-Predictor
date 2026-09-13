"""API 계층 — FastAPI 라우터, pydantic 스키마, SQLite 저장소.

물리 계층은 이 패키지를 임포트하지 않는다. 의존 방향은 api → physics/rules 단방향이다.
"""

from .app import VALIDATION_NOTE, create_app
from .store import DEFAULT_DB_PATH, RunStore

__all__ = ["VALIDATION_NOTE", "create_app", "DEFAULT_DB_PATH", "RunStore"]
