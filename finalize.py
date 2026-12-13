"""Финальное объединение двух порядков и проверка файла.

score = 1/(6 + rb) + 2/(6 + rg), где rb — позиция в базовой сотне
(по listwise), rg — позиция в графовом списке (contact + 0.65*listwise).
Граф только переставляет базовую сотню: LEFT JOIN идёт от неё, поэтому
Recall@100 обеих выдач одинаков, а объявления, которых нет в графовой
ветке, просто получают второе слагаемое 0.
"""
import csv
import hashlib
import tempfile
from pathlib import Path

import duckdb

from common import quote


def build(data, cache, output):
    data, cache, output = Path(data), Path(cache), Path(output)
    db = duckdb.connect()
    db.execute("SET threads=4; SET memory_limit='2GB'")
    for name in ("requests", "history", "catalog", "scored", "scored7"):
        root = cache if name.startswith("scored") else data
        db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({quote(root / (name + '.parquet'))})")

    db.execute("""
        CREATE TEMP TABLE top_ten AS
        WITH base AS (
            SELECT request_id, item_id,
                row_number() OVER (PARTITION BY request_id ORDER BY listwise DESC, item_id) rb
            FROM scored QUALIFY rb <= 100
        ), graph AS (
            SELECT request_id, item_id, row_number() OVER (
                PARTITION BY request_id
                ORDER BY contact + 0.65 * listwise DESC, item_id
            ) rg FROM scored7
        )
        SELECT request_id, item_id, row_number() OVER (
            PARTITION BY request_id
            ORDER BY 1/(6 + rb) + coalesce(2/(6 + rg), 0) DESC, item_id
        ) pos
        FROM base LEFT JOIN graph USING (request_id, item_id)
        QUALIFY pos <= 10
    """)

    # Контакты до отсечения: их нельзя рекомендовать повторно.
    db.execute("""
        CREATE TEMP TABLE contacts AS
        SELECT DISTINCT user_id, item_id FROM history SEMI JOIN requests USING (user_id)
        WHERE event_type = 'first_text_message' AND event_time_offset_us < 0
    """)
    db.execute("""
        CREATE TEMP TABLE anchors AS
        SELECT r.*, c.microcat_id, c.region_id FROM requests r
        JOIN catalog c ON c.item_id = r.anchor_item_id
    """)

    # Проверка 1: каталог, группа, не опора, нет прошлого контакта.
    violations = db.sql("""
        SELECT count(*) FROM top_ten t LEFT JOIN anchors a USING (request_id)
        LEFT JOIN catalog c ON c.item_id = t.item_id
        LEFT JOIN contacts m ON m.user_id = a.user_id AND m.item_id = t.item_id
        WHERE a.request_id IS NULL OR c.item_id IS NULL OR t.item_id = a.anchor_item_id
           OR c.microcat_id IS DISTINCT FROM a.microcat_id
           OR c.region_id IS DISTINCT FROM a.region_id
           OR m.item_id IS NOT NULL
    """).fetchone()[0]
    if violations:
        raise ValueError(f"Eligible recommendations: {violations}")

    # Проверка 2: короткий список допустим, только если в группе правда
    # не хватает объявлений (случай r_-1980410388_484156558 — всего три).
    short = db.sql("""
        WITH sizes AS (
            SELECT request_id, count(*) n FROM top_ten GROUP BY request_id
        )
        SELECT a.request_id FROM anchors a LEFT JOIN sizes USING (request_id)
        JOIN catalog c ON c.microcat_id = a.microcat_id AND c.region_id = a.region_id
        ANTI JOIN contacts m ON m.user_id = a.user_id AND m.item_id = c.item_id
        WHERE coalesce(n, 0) < 10 AND c.item_id <> a.anchor_item_id
        GROUP BY a.request_id, n HAVING count(DISTINCT c.item_id) > coalesce(n, 0)
    """).fetchall()
    if short:
        raise ValueError(f"Incomplete candidate pool: {short[:5]}")

    rows = db.sql("""
        SELECT request_id, coalesce(string_agg(item_id::varchar, ' ' ORDER BY pos), '') item_ids
        FROM requests LEFT JOIN top_ten USING (request_id)
        GROUP BY request_id ORDER BY request_id
    """).fetchall()
    if len(rows) != db.sql("SELECT count(*) FROM requests").fetchone()[0]:
        raise ValueError("Duplicate request IDs")
    if any(len(ids.split()) != len(set(ids.split())) for _, ids in rows):
        raise ValueError("Duplicate item IDs")

    # Пишем во временную папку и перечитываем: ошибка в порядке или
    # кодировке не должна попасть в финальный файл.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "answer.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            writer.writerows(rows)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != ["request_id", "item_ids"] or list(map(tuple, reader)) != rows:
                raise ValueError("CSV verification failed")
        print("Requests:", len(rows), "SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())
        path.replace(output)
    db.close()
