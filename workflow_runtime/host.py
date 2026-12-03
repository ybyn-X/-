"""Scope the writer and its epoch to one host lifetime."""
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from .sqlite_store import SQLiteStore


@asynccontextmanager
async def open_host_store(data_dir: Path):
    store = SQLiteStore(data_dir)
    try:
        await store.open()
        yield store, uuid4().hex
    finally:
        await store.close()
