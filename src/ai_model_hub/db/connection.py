import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ai_model_hub.db.schema import MIGRATION_2, SCHEMA, SCHEMA_VERSION


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Версия схемы базы данных новее поддерживаемой")
            if version < SCHEMA_VERSION:
                connection.execute("BEGIN IMMEDIATE")
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                version = 1
            if version == 1:
                for statement in MIGRATION_2:
                    connection.execute(statement)
                connection.execute("PRAGMA user_version = 2")
