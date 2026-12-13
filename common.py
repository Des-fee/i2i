"""Общие утилиты: константы, подключение DuckDB, SQL-литералы.

Весь пайплайн считается в DuckDB: 103 млн событий истории не влезают в
память, поэтому тяжёлые шаги режутся на части (PARTS) и сбрасывают
промежуточные данные на диск.
"""
from pathlib import Path

import duckdb

DAY = 86_400_000_000   # сутки в микросекундах — так размечено время в задаче
PARTS = 5              # hash(x) % PARTS стабилен между этапами, поэтому части
                       # одного запроса всегда попадают в одну и ту же партию


def quote(value):
    """SQL-литерал строки или пути (с экранированием кавычек)."""
    return "'" + str(value).replace("'", "''") + "'"


def connect(cache, memory="3GB", threads=3):
    """DuckDB с лимитом памяти и spill в каталог кэша.

    memory_limit — не потолок производительности, а порог, после которого
    DuckDB сбрасывает промежуточные данные на диск вместо падения по OOM.
    """
    db = duckdb.connect()
    db.execute(f"SET threads={threads}")
    db.execute(f"SET memory_limit={quote(memory)}")
    db.execute("SET preserve_insertion_order=false")
    db.execute(f"SET temp_directory={quote(Path(cache) / 'spill')}")
    return db


def view(db, name, path):
    """VIEW над parquet-файлом: данные не копируются в память."""
    db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({quote(path)})")


def table(db, name, sql):
    """Материализованная TEMP TABLE: переиспользуется несколькими запросами."""
    db.execute(f"CREATE TEMP TABLE {name} AS {sql}")


def parquet(db, sql, path):
    """COPY результата запроса в parquet со сжатием ZSTD."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db.execute(f"COPY ({sql}) TO {quote(path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
