"""Спрос и прокси времени просмотра.

В журнале нет длительности просмотра — только момент события. Разрыв до
следующего действия покупателя служит верхней оценкой внимания: ушёл через
2 секунды — «отскок», задержался на минуту — вероятно, читал объявление.
"""
from pathlib import Path

from common import DAY, connect, parquet, table, view


def build(data, cache, cutoff):
    data, cache = Path(data), Path(cache)
    db = connect(cache, memory="2GB", threads=4)
    view(db, "history", data / "history.parquet")

    # lead/lag по покупателю: для каждого события знаем соседние.
    table(db, "recent", f"""
        SELECT user_id, item_id, event_time_offset_us t, event_type,
               lead(item_id) OVER w next_item, lag(item_id) OVER w prev_item,
               lead(event_time_offset_us) OVER w next_time,
               lag(event_time_offset_us) OVER w prev_time
        FROM history
        WHERE event_time_offset_us >= {cutoff - 5 * DAY} AND event_time_offset_us < {cutoff}
        WINDOW w AS (PARTITION BY user_id ORDER BY event_time_offset_us, item_id, event_type)
    """)

    # events1/6/24 — спрос за 1, 6 и 24 часа; engaged/bounced — прокси
    # внимания; mean_dwell — среднее ln(1+секунды), чтобы длинный хвост
    # не перевешивал короткие просмотры.
    table(db, "demand", f"""
        SELECT item_id,
            count(*) FILTER (WHERE t >= {cutoff - DAY / 24}) events1,
            count(*) FILTER (WHERE t >= {cutoff - DAY / 4}) events6,
            count(*) FILTER (WHERE t >= {cutoff - DAY}) events24,
            count(*) FILTER (WHERE t >= {cutoff - DAY} AND event_type = 'first_text_message') contacts24,
            count(*) FILTER (WHERE t >= {cutoff - DAY} AND event_type = 'favorite') saves24,
            count(*) FILTER (WHERE event_type = 'view'
                AND next_time - t BETWEEN 10000000 AND 600000000) engaged,
            count(*) FILTER (WHERE event_type = 'view'
                AND next_time - t BETWEEN 0 AND 3000000) bounced,
            avg(ln(1 + (next_time - t) / 1e6)) FILTER (
                WHERE event_type = 'view' AND next_time - t BETWEEN 0 AND 600000000) mean_dwell,
            count(*) recent_events
        FROM recent GROUP BY item_id
    """)
    parquet(db, "SELECT * FROM demand", cache / "demand.parquet")
    print("demand rows", db.execute("SELECT count(*) FROM demand").fetchone()[0], flush=True)
    db.close()
