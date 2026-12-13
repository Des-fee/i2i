"""Соседские признаки ветки A: что делали покупатели, похожие на меня.

Co-visit граф отвечает «что похоже на опору», а этот модуль — «кто ещё
трогал то же самое и что он делал дальше». Это user-based CF с весами
по важности seed-объявлений и свежести действий.
"""
from pathlib import Path

from common import DAY, PARTS, connect, parquet, table, view


def build(data, cache, cutoff):
    data, cache = Path(data), Path(cache)
    db = connect(cache, memory="2500MB", threads=4)
    for name in ("pool", "q"):
        view(db, name, cache / f"{name}.parquet")
    view(db, "history", data / "history.parquet")

    # seeds: опора (важность 1) + до 5 последних личных объявлений.
    # Важность падает с возрастом и растёт от избранного; делим на sqrt
    # позиции, чтобы пятое объявление не весило как опора.
    table(db, "seeds", """
        SELECT request_id, user_id, anchor_item_id item_id,
               1.0::DOUBLE importance, 1 is_anchor FROM q
        UNION ALL
        SELECT p.request_id, q.user_id, p.item_id,
               (1 + 0.5 * favorite) * exp(-age_days / 3) / sqrt(recency_rank), 0
        FROM pool p JOIN q USING (request_id) WHERE recency_rank <= 5
    """)

    # Кто и когда трогал seeds до отсечения.
    table(db, "touch", f"""
        SELECT h.user_id, h.item_id, max(event_time_offset_us) t, count(*) n,
               max((event_type = 'first_text_message')::INT) contact
        FROM history h SEMI JOIN seeds USING (item_id)
        WHERE event_time_offset_us < {cutoff}
        GROUP BY h.user_id, h.item_id
    """)

    # Соседи: пересечение по seeds, до 120 на запрос.
    table(db, "neighbors", """
        SELECT s.request_id, t.user_id, count(*) matches_n,
               sum(s.importance) overlap_weight, max(is_anchor) saw_anchor,
               max(t.t) latest, max(t.t) FILTER (WHERE is_anchor = 1) anchor_t,
               sum(t.contact) contact_seeds
        FROM seeds s JOIN touch t USING (item_id) WHERE s.user_id <> t.user_id
        GROUP BY s.request_id, t.user_id
        QUALIFY row_number() OVER (
            PARTITION BY s.request_id
            ORDER BY matches_n DESC, overlap_weight DESC, latest DESC, t.user_id
        ) <= 120
    """)

    # Что соседи делали за 14 суток в той же группе.
    table(db, "relevant", f"""
        SELECT h.user_id, h.item_id, h.microcat_id, h.region_id,
               max(h.event_time_offset_us) t, min(h.event_time_offset_us) first_t,
               max(h.event_time_offset_us) FILTER (WHERE h.event_type = 'first_text_message') msg_t,
               count(*) n, max((event_type = 'favorite')::INT) saved
        FROM history h SEMI JOIN neighbors USING (user_id)
        SEMI JOIN (SELECT DISTINCT microcat_id, region_id FROM q) g USING (microcat_id, region_id)
        WHERE event_time_offset_us < {cutoff} AND event_time_offset_us >= {cutoff - 14 * DAY}
        GROUP BY h.user_id, h.item_id, h.microcat_id, h.region_id
    """)
    table(db, "events", """
        SELECT *, count(*) OVER (PARTITION BY user_id, microcat_id, region_id) degree
        FROM relevant
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id ORDER BY t DESC, item_id
        ) <= 48
    """)
    db.execute("DROP TABLE relevant")
    table(db, "links", """
        SELECT n.*, q.microcat_id, q.region_id
        FROM neighbors n JOIN q USING (request_id)
    """)

    for part in range(PARTS):
        # w = overlap^2 / sqrt(degree+2): квадрат важности пересечения и
        # штраф за гипер-активных соседей, у которых «похоже» всё подряд.
        query = f"""
        WITH pairs AS (
            SELECT l.request_id, e.item_id, l.saw_anchor, l.matches_n, l.overlap_weight,
                   e.msg_t, e.saved, e.n, e.degree, l.anchor_t, l.latest, e.first_t, e.t,
                   pow(l.overlap_weight, 2) / sqrt(e.degree + 2) w
            FROM links l JOIN events e USING (user_id, microcat_id, region_id)
            WHERE hash(l.request_id) % {PARTS} = {part}
        )
        SELECT request_id, item_id, count(*) nn_users,
               sum(w) nn_mass, sum(w * exp(-abs(t - latest) / {DAY / 6})) nn_time,
               max(matches_n) best_overlap, sum(w * saved) nn_saves,
               sum(w * ln(1 + n)) nn_repeat,
               sum(w) FILTER (WHERE msg_t IS NOT NULL) nn_leads,
               sum(w) FILTER (WHERE msg_t BETWEEN latest AND latest + {DAY}) view_lead,
               sum(w) FILTER (WHERE msg_t BETWEEN anchor_t AND anchor_t + {DAY}) anchor_lead,
               sum(w) FILTER (WHERE first_t BETWEEN anchor_t AND anchor_t + {DAY / 24}) next_hour,
               sum(w * exp(-abs(anchor_t - t) / {DAY / 288})) fast_pair,
               sum(w * exp(-abs(anchor_t - first_t) / {DAY / 24})) early_pair,
               sum(w * exp(-({cutoff} - t) / {2 * DAY})) recent_mass,
               sum(w) FILTER (WHERE matches_n >= 2) multi,
               min(abs(t - anchor_t)) / {DAY} closest
        FROM pairs GROUP BY request_id, item_id
        """
        if part == 0:
            table(db, "edges", query)
        else:
            db.execute("INSERT INTO edges " + query)
        print(f"edges {part + 1}/{PARTS}", flush=True)

    parquet(db, "SELECT * FROM edges", cache / "edges.parquet")
    print("edges rows", db.execute("SELECT count(*) FROM edges").fetchone()[0], flush=True)
    db.close()
