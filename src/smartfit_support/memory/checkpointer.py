"""Conversation memory: LangGraph saves each session's state in SQLite."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from smartfit_support.config import get_settings


@asynccontextmanager
async def open_checkpointer(db_path: Path | None = None) -> AsyncIterator[AsyncSqliteSaver]:
    path = db_path or get_settings().database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver
