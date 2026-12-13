"""Точка входа: готовит события, считает обе ветки, собирает answer.csv.

    python run.py --data data --cache cache/predict --output answer.csv

Каталог кэша должен быть пустым: в нём остаются промежуточные parquet
объёмом в гигабайты, и их нельзя переиспользовать между запусками.
"""
import argparse
from pathlib import Path

import duckdb

import demand
import expand
import finalize
import merge
import neighbors
import pool
import rank
import walk
from common import connect, quote

ROOT = Path(__file__).resolve().parent


def sort_events(data, cache):
    """Одна сортировка истории: по группе и покупателю.

    Дальше walk читает группы потоково и не сортирует 100 млн строк заново.
    kind: view=1, favorite=2, first_text_message=3 — целое кодирует силу
    действия и занимает 1 байт вместо строки.
    """
    db = duckdb.connect()
    db.execute("SET threads=4; SET memory_limit='2500MB'")
    db.execute(f"SET temp_directory={quote(cache / 'sort_spill')}")
    db.execute(f"""
        COPY (
            SELECT user_id, item_id, microcat_id, region_id,
                   event_time_offset_us t,
                   CASE event_type WHEN 'first_text_message' THEN 3
                        WHEN 'favorite' THEN 2 ELSE 1 END::TINYINT kind
            FROM {quote(data / 'history.parquet')}
            WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
            ORDER BY microcat_id, region_id, user_id, item_id
        ) TO {quote(cache / 'sorted7.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()

    data, cache = args.data.resolve(), args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if any(cache.iterdir()):
        parser.error("Choose an empty cache folder for each run")

    sort_events(data, cache)
    day = cache / "test4"          # отсечение T = 0, cutoff отсчитывается от него
    day.mkdir(parents=True, exist_ok=True)

    # Ветка A: пул кандидатов → соседские признаки → расширение пула.
    pool.build(data, day, cutoff=0, sample=1)
    neighbors.build(data, day, 0)
    expand.build(data, day)

    # Ветка B: спрос по времени просмотра → блуждания по графу → слияние.
    demand.build(data, day, 0)
    walk.run(cache, 0)
    merge.build(data, day)

    db = connect(day, memory="2GB", threads=4)
    rank.score(db, day, "expanded_*.parquet", ROOT / "models" / "base",
               "scored.parquet", "extra", with_contact=False)
    rank.score(db, day, "graph7_*.parquet", ROOT / "models" / "graph",
               "scored7.parquet", "from_walk", with_contact=True)
    db.close()

    finalize.build(data, day, args.output)


if __name__ == "__main__":
    main()
