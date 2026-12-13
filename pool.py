"""Пул кандидатов ветки A: шесть источников и ~50 признаков на пару.

Всё, что не попало в пул, для ранжировщика не существует. Поэтому источники
намеренно разные: похожее на опору, популярное в группе, личная история,
перенос интереса с последних просмотров, холодные объявления.
"""
from pathlib import Path

from common import DAY, PARTS, connect, parquet, table, view


def build(data, cache, cutoff=0, sample=1, lookback_days=30):
    data, cache = Path(data), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if cutoff > 0 or -DAY < cutoff < 0:
        raise ValueError("cutoff: 0 для теста или отрицательное число суток")

    db = connect(cache, memory="3GB", threads=3)
    for name in ("history", "catalog", "requests"):
        view(db, name, data / f"{name}.parquet")

    lookback = cutoff - lookback_days * DAY

    # --- 1. Запросы и допустимые цели -------------------------------------
    if cutoff < 0:
        # Исторический срез: запросы строим сами, повторяя правило теста —
        # последний просмотр активного объявления в группе за сутки до T
        # у покупателей, у которых в следующие сутки был контакт.
        table(db, "future", f"""
            SELECT DISTINCT user_id, item_id FROM history
            WHERE event_type = 'first_text_message' AND event_time_offset_us >= {cutoff}
              AND event_time_offset_us < {cutoff + DAY}
        """)
        table(db, "raw_requests", f"""
            SELECT concat('v_', user_id, '_', microcat_id, '_', region_id) request_id,
                   user_id, item_id anchor_item_id, event_time_offset_us anchor_view_offset_us
            FROM history SEMI JOIN future USING (user_id)
            WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - DAY}
              AND event_time_offset_us < {cutoff}
              AND hash(user_id) % {sample} = 0
            QUALIFY row_number() OVER (
                PARTITION BY user_id, microcat_id, region_id
                ORDER BY event_time_offset_us DESC, item_id
            ) = 1
        """)
    else:
        table(db, "raw_requests", "SELECT * FROM requests")

    # Опоры может не быть в каталоге (объявление снято): тогда берём её
    # последние метаданные из истории, иначе запрос потеряет свою группу.
    table(db, "anchors", f"""
        WITH ids AS (SELECT DISTINCT anchor_item_id item_id FROM raw_requests),
        missing AS (SELECT ids.item_id FROM ids ANTI JOIN catalog USING (item_id)),
        latest AS (
            SELECT h.item_id, h.microcat_id, h.region_id, h.location_id
            FROM history h SEMI JOIN missing USING (item_id)
            WHERE event_time_offset_us < {cutoff}
            QUALIFY row_number() OVER (
                PARTITION BY h.item_id ORDER BY event_time_offset_us DESC,
                h.microcat_id, h.region_id, h.location_id
            ) = 1
        )
        SELECT c.* FROM catalog c SEMI JOIN ids USING (item_id)
        UNION ALL BY NAME SELECT * FROM latest
    """)
    table(db, "request_meta", """
        SELECT r.*, a.microcat_id, a.region_id, a.location_id
        FROM raw_requests r LEFT JOIN anchors a ON r.anchor_item_id = a.item_id
    """)

    if cutoff < 0:
        # На валидации оставляем только запросы с хотя бы одной допустимой целью.
        table(db, "eligible", """
            SELECT DISTINCT r.request_id, f.item_id FROM request_meta r
            JOIN future f USING (user_id)
            JOIN catalog a ON a.item_id = f.item_id AND a.region_id = r.region_id
                AND a.microcat_id = r.microcat_id
            WHERE f.item_id <> r.anchor_item_id
        """)
        table(db, "q", "SELECT * FROM request_meta SEMI JOIN eligible USING (request_id)")
    else:
        table(db, "q", "SELECT * FROM request_meta")

    # --- 2. Активные объявления и запрещённые контакты --------------------
    table(db, "groups", """
        SELECT DISTINCT microcat_id, region_id FROM q
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """)
    table(db, "active", "SELECT c.* FROM catalog c SEMI JOIN groups USING (microcat_id, region_id)")
    table(db, "messages", f"""
        SELECT DISTINCT h.user_id, h.item_id FROM history h
        SEMI JOIN (SELECT DISTINCT user_id FROM q) u USING (user_id)
        WHERE event_type = 'first_text_message' AND event_time_offset_us < {cutoff}
    """)
    if cutoff < 0:
        table(db, "labels", """
            SELECT e.* FROM eligible e JOIN q USING (request_id)
            ANTI JOIN messages m ON m.user_id = q.user_id AND m.item_id = e.item_id
        """)

    # items = активный каталог + опоры, которых в нём нет
    db.execute("""
        CREATE TEMP VIEW items AS SELECT * FROM active
        UNION ALL BY NAME SELECT a.* FROM anchors a ANTI JOIN active USING (item_id)
    """)

    # --- 3. Сила взаимодействия и популярность ---------------------------
    # strength — максимум по событиям пары: свежее и сильное действие
    # доминирует; веса view/favorite/message = 1/2/3, затухание 10 суток.
    table(db, "interactions", f"""
        WITH grouped AS (
            SELECT h.user_id, h.item_id,
                   max(event_time_offset_us) last_event,
                   min(event_time_offset_us) first_event,
                   count(*)::INTEGER frequency,
                   max((event_type = 'first_text_message')::INTEGER) contacted,
                   max(CASE event_type WHEN 'first_text_message' THEN 3.0
                        WHEN 'favorite' THEN 2.0 ELSE 1.0 END
                       * exp(-({cutoff} - event_time_offset_us) / {10.0 * DAY})) strength,
                   max(CASE WHEN event_type = 'favorite' THEN 1 ELSE 0 END) favorite
            FROM history h SEMI JOIN items USING (item_id)
            WHERE event_time_offset_us >= {lookback} AND event_time_offset_us < {cutoff}
            GROUP BY h.user_id, h.item_id
        )
        SELECT g.*, i.microcat_id, i.region_id FROM grouped g JOIN items i USING (item_id)
    """)
    table(db, "popularity", f"""
        SELECT item_id, sum(strength) mass,
               ({cutoff} - min(first_event)) / {DAY} observed_days,
               sum(exp(-({cutoff} - last_event) / {DAY / 12})) hot,
               sum(favorite * exp(-({cutoff} - last_event) / {DAY})) recent_saves,
               sum(frequency)::INTEGER events, count(*) audience,
               sum(contacted)::INTEGER contacts, sum(favorite)::INTEGER saves,
               sum(exp(-({cutoff} - last_event) / {DAY / 2})) heat,
               sum(contacted * exp(-({cutoff} - last_event) / {2 * DAY})) leads,
               ({cutoff} - max(last_event)) / {DAY} idle
        FROM interactions GROUP BY item_id
    """)
    table(db, "popular", """
        SELECT a.*, p.mass, p.heat, p.leads FROM active a JOIN popularity p USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY microcat_id, region_id
            ORDER BY (heat + leads * 4 + mass * 0.1) DESC, item_id
        ) <= 128
    """)
    table(db, "personal", """
        SELECT i.*, row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id
            ORDER BY last_event DESC, item_id) recency_rank
        FROM interactions i
        SEMI JOIN (SELECT DISTINCT user_id, microcat_id, region_id FROM q) u
        USING (user_id, microcat_id, region_id)
        SEMI JOIN active USING (item_id)
        ANTI JOIN messages USING (user_id, item_id)
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id
            ORDER BY strength DESC, last_event DESC, item_id
        ) <= 32
    """)
    # seeds — до пяти последних личных объявлений: от них идёт перенос интереса
    table(db, "seeds", """
        SELECT q.request_id, i.item_id, i.strength, i.recency_rank
        FROM q JOIN personal i USING (user_id, microcat_id, region_id)
        WHERE i.item_id <> q.anchor_item_id AND i.recency_rank <= 5
    """)
    table(db, "profile", """
        SELECT i.user_id, i.microcat_id, i.region_id, a.location_id,
               count(*) loc_count, sum(i.favorite) loc_saves, sum(i.strength) loc_mass
        FROM personal i JOIN active a USING (item_id, microcat_id, region_id)
        GROUP BY ALL
    """)

    # --- 4. Co-visit граф: похожие объявления ----------------------------
    # source — покупатели, трогавшие опору или личные seeds;
    # recent — их последние 18 объявлений в той же группе.
    table(db, "source", """
        SELECT r.user_id, r.item_id, r.microcat_id, r.region_id, r.last_event, r.strength
        FROM interactions r
        SEMI JOIN (SELECT anchor_item_id item_id FROM q UNION SELECT item_id FROM seeds) ids
        USING (item_id)
    """)
    table(db, "recent", """
        SELECT i.user_id, i.item_id, i.microcat_id, i.region_id, i.last_event,
               i.strength, i.contacted, i.favorite
        FROM interactions i
        SEMI JOIN source USING (user_id, microcat_id, region_id)
        SEMI JOIN active USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id
            ORDER BY last_event DESC, strength DESC, item_id
        ) <= 18
    """)
    db.execute("DROP TABLE interactions")
    for part in range(PARTS):
        # support растёт от силы обоих концов и близости во времени; деление
        # на массу гасит популярные объявления, которые соседствуют со всем.
        graph_sql = f"""
        WITH pairs AS (
            SELECT s.item_id anchor_item_id, r.item_id,
                   sum(r.contacted) pair_contacts,
                   sum(r.favorite) pair_saves,
                   sum(exp(-abs(s.last_event - r.last_event) / {DAY / 288})) session_pairs,
                   sum((r.last_event > s.last_event)::INT) forward_pairs,
                   count(*) pair_count,
                   sum(exp(-abs(s.last_event - r.last_event) / {DAY / 24})) close_pairs,
                   sum(sqrt(s.strength * r.strength)
                       * exp(-abs(s.last_event - r.last_event) / {3.0 * DAY})) support
            FROM source s JOIN recent r USING (user_id, microcat_id, region_id)
            WHERE hash(s.item_id) % {PARTS} = {part} AND s.item_id <> r.item_id
              AND abs(s.last_event - r.last_event) <= {7 * DAY}
            GROUP BY s.item_id, r.item_id
        )
        SELECT g.*,
               support / pow(5 + p.mass, 0.30) / pow(5 + a.mass, 0.25) similarity
        FROM pairs g JOIN popularity p USING (item_id)
        JOIN popularity a ON a.item_id = g.anchor_item_id
        QUALIFY row_number() OVER (
            PARTITION BY g.anchor_item_id ORDER BY similarity DESC, g.item_id
        ) <= 128
        """
        if part == 0:
            table(db, "graph", graph_sql)
        else:
            db.execute("INSERT INTO graph " + graph_sql)
        print(f"graph {part + 1}/{PARTS}", flush=True)
    db.execute("DROP TABLE source")
    db.execute("DROP TABLE recent")

    # --- 5. Остальные источники ------------------------------------------
    table(db, "local_top", """
        SELECT a.item_id, a.location_id, a.microcat_id, a.region_id
        FROM active a JOIN popularity p USING (item_id)
        SEMI JOIN q USING (microcat_id, region_id, location_id)
        QUALIFY row_number() OVER (
            PARTITION BY a.microcat_id, a.region_id, a.location_id
            ORDER BY (p.heat + 4 * p.leads + p.mass * 0.1) DESC, a.item_id
        ) <= 64
    """)
    # related — кандидаты от личных seeds через тот же граф
    table(db, "related", """
        SELECT s.request_id, g.item_id, count(*)::INTEGER seed_count,
               sum(g.similarity * s.strength / sqrt(s.recency_rank)) seed_score,
               max(g.similarity) best_seed,
               sum(g.pair_contacts) seed_contacts, sum(g.session_pairs) seed_sessions
        FROM seeds s JOIN graph g ON s.item_id = g.anchor_item_id
        GROUP BY s.request_id, g.item_id
        QUALIFY row_number() OVER (
            PARTITION BY s.request_id ORDER BY seed_score DESC, g.item_id
        ) <= 100
    """)
    table(db, "cold", """
        SELECT a.item_id, a.microcat_id, a.region_id, a.location_id FROM active a
        SEMI JOIN q USING (microcat_id, region_id, location_id)
        ANTI JOIN popularity p USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY a.microcat_id, a.region_id, a.location_id
            ORDER BY hash(a.item_id), a.item_id
        ) <= 12
    """)

    # --- 6. Сборка пула: union источников + дедупликация ------------------
    # legacy=1 означает «обычный» источник, legacy=0 — добавку, которую
    # фильтр первой ступени может выбрать, но приоритет у проверенных.
    for part in range(PARTS):
        candidate_sql = f"""
        WITH batch AS (SELECT * FROM q WHERE hash(request_id) % {PARTS} = {part}), pool AS (
            SELECT request_id, g.item_id, similarity, 1 legacy FROM batch JOIN graph g USING (anchor_item_id)
            UNION ALL
            SELECT request_id, p.item_id, 0, 1 FROM batch JOIN popular p USING (microcat_id, region_id)
            UNION ALL
            SELECT request_id, p.item_id, 0, 1 FROM batch JOIN local_top p USING (microcat_id, region_id, location_id)
            UNION ALL
            SELECT request_id, p.item_id, 0, 1 FROM batch JOIN personal p USING (user_id, microcat_id, region_id)
            UNION ALL
            SELECT request_id, item_id, 0, 0 FROM related WHERE hash(request_id) % {PARTS} = {part}
            UNION ALL
            SELECT request_id, p.item_id, 0, 0 FROM batch JOIN cold p USING (microcat_id, region_id, location_id)
        ),
        dedup AS (
            SELECT request_id, item_id, max(similarity) similarity, max(legacy) legacy
            FROM pool GROUP BY ALL
        )
        SELECT q.request_id, c.item_id, c.similarity,
               coalesce(g.pair_count, 0) pair_count, coalesce(g.pair_contacts, 0) pair_contacts,
               coalesce(g.close_pairs, 0) close_pairs, coalesce(g.support, 0) support,
               p.mass, p.audience, p.contacts, p.saves, p.heat, p.leads, p.idle,
               (p.contacts + 0.5) / (p.audience + 10) contact_rate,
               p.heat / (p.mass + 1) trend,
               (q.location_id = a.location_id)::INTEGER same_location,
               coalesce(i.frequency, 0) frequency, coalesce(i.favorite, 0) favorite,
               coalesce(i.strength, 0) strength,
               coalesce(({cutoff} - i.last_event) / {DAY}, 99) age_days,
               coalesce(abs(i.last_event - q.anchor_view_offset_us) / {DAY}, 99) distance_days,
               ({cutoff} - q.anchor_view_offset_us) / {DAY} anchor_age,
               coalesce(g.pair_saves, 0) pair_saves, coalesce(g.session_pairs, 0) session_pairs,
               coalesce(g.forward_pairs, 0) forward_pairs, p.hot, p.observed_days, p.events,
               p.recent_saves,
               coalesce(i.recency_rank, 99) recency_rank,
               coalesce((i.last_event - i.first_event) / {DAY}, 0) interaction_span,
               coalesce(r.seed_count, 0) seed_count, coalesce(r.seed_score, 0) seed_score,
               coalesce(r.best_seed, 0) best_seed, coalesce(r.seed_contacts, 0) seed_contacts,
               coalesce(r.seed_sessions, 0) seed_sessions, coalesce(u.loc_count, 0) loc_count,
               coalesce(u.loc_mass, 0) loc_mass, coalesce(u.loc_saves, 0) loc_saves,
               coalesce(g.pair_count, 0) / sqrt(1 + coalesce(p.audience, 0)) normalized_pairs,
               coalesce(g.close_pairs, 0) / (1 + coalesce(g.pair_count, 0)) close_share,
               (p.item_id IS NULL)::INT cold_start,
               c.legacy
        FROM dedup c JOIN batch q USING (request_id)
        LEFT JOIN graph g ON g.anchor_item_id = q.anchor_item_id AND g.item_id = c.item_id
        JOIN active a ON a.item_id = c.item_id
            AND a.microcat_id = q.microcat_id AND a.region_id = q.region_id
        ANTI JOIN messages m ON m.user_id = q.user_id AND m.item_id = c.item_id
        LEFT JOIN popularity p ON p.item_id = c.item_id
        LEFT JOIN personal i ON i.user_id = q.user_id AND i.item_id = c.item_id
        LEFT JOIN related r ON r.request_id = c.request_id AND r.item_id = c.item_id
        LEFT JOIN profile u ON u.user_id = q.user_id AND u.microcat_id = q.microcat_id
            AND u.region_id = q.region_id AND u.location_id = a.location_id
        WHERE c.item_id <> q.anchor_item_id
        """
        if part == 0:
            table(db, "candidates", candidate_sql)
        else:
            db.execute("INSERT INTO candidates " + candidate_sql)
        print(f"candidates {part + 1}/{PARTS}", flush=True)

    # На тесте меток нет: создаём пустую таблицу той же схемы.
    if cutoff == 0:
        db.execute("CREATE TEMP TABLE labels AS SELECT request_id, item_id FROM candidates LIMIT 0")

    parquet(db, """
        SELECT c.*, (l.item_id IS NOT NULL)::INT AS label
        FROM candidates c LEFT JOIN labels l USING (request_id, item_id)
    """, cache / "pool.parquet")
    parquet(db, "SELECT * FROM labels", cache / "labels.parquet")
    parquet(db, "SELECT * FROM q", cache / "q.parquet")
    parquet(db, "SELECT * FROM messages", cache / "messages.parquet")
    print("pool rows", db.execute("SELECT count(*) FROM candidates").fetchone()[0], flush=True)
    db.close()
