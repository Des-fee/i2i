"""Добавляет соседских кандидатов и нормирует признаки внутри запроса.

Абсолютные значения (масса, heat, сходство) плохо сравнимы между запросами:
в узкой микрокатегории «масса 50» — много, в широкой — мало. Поэтому здесь
появляются доли от максимума по запросу и производные отношения.
"""
from pathlib import Path

from common import PARTS, connect, parquet, view


def build(data, cache):
    data, cache = Path(data), Path(cache)
    db = connect(cache, memory="2GB", threads=3)
    for name in ("pool", "q", "edges", "labels", "messages"):
        view(db, name, cache / f"{name}.parquet")
    view(db, "catalog", data / "catalog.parquet")

    for part in range(PARTS):
        cond = f"hash(request_id) % {PARTS} = {part}"
        db.execute(f"CREATE OR REPLACE TEMP TABLE base AS SELECT * FROM pool WHERE {cond}")
        db.execute(f"CREATE OR REPLACE TEMP TABLE links AS SELECT * FROM edges WHERE {cond}")
        # Кандидаты, которых не было в базовом пуле: до 60 на запрос.
        # Приоритет — тем, на кого соседи реально доходили до контакта.
        db.execute("""
            CREATE OR REPLACE TEMP TABLE extras AS
            WITH fresh AS (
                SELECT l.request_id, l.item_id, q.user_id, q.anchor_view_offset_us,
                       (q.location_id = a.location_id) same_location,
                       l.nn_mass + coalesce(l.nn_time, 0) + 3 * coalesce(l.view_lead, 0)
                       + coalesce(l.fast_pair, 0) + coalesce(l.recent_mass, 0) importance
                FROM links l JOIN q USING (request_id)
                ANTI JOIN base b ON b.request_id = l.request_id AND b.item_id = l.item_id
                JOIN catalog a ON a.item_id = l.item_id AND a.region_id = q.region_id
                    AND a.microcat_id = q.microcat_id
                ANTI JOIN messages m ON m.user_id = q.user_id AND m.item_id = l.item_id
                WHERE l.item_id <> q.anchor_item_id
                QUALIFY row_number() OVER (
                    PARTITION BY l.request_id ORDER BY importance DESC, l.item_id
                ) <= 60
            )
            SELECT f.request_id, f.item_id, f.same_location::INT same_location,
                   (l.item_id IS NOT NULL)::INT AS label, 0::INT AS cold_start,
                   0::INT AS frequency, 0::INT AS favorite, 0::INT AS strength,
                   99::INT AS recency_rank, 99::INT AS age_days, 1::INT AS extra
            FROM fresh f LEFT JOIN labels l USING (request_id, item_id)
        """)
        parquet(db, f"""
        WITH combined AS (
            SELECT b.*, 0::INT AS extra FROM base b
            UNION ALL BY NAME SELECT * FROM extras
        ), enriched AS (
            SELECT c.* EXCLUDE (anchor_age), l.* EXCLUDE (request_id, item_id),
                   max(c.anchor_age) OVER w anchor_age,
                   sum((c.frequency > 0)::INT) OVER w seen_count,
                   sum(c.favorite) OVER w saved_count,
                   max(c.frequency) OVER w max_freq,
                   max(l.nn_mass) OVER w max_weight,
                   max(l.fast_pair) OVER w max_fast,
                   max(c.similarity) OVER w max_sim,
                   max(c.seed_score) OVER w max_seed,
                   max(c.heat) OVER w max_heat,
                   max(c.pair_count) OVER w max_pair,
                   max(c.strength) OVER w max_strength
            FROM combined c LEFT JOIN links l USING (request_id, item_id)
            WINDOW w AS (PARTITION BY c.request_id)
        )
        SELECT *,
            nn_mass / (max_weight + 0.001) weight_share,
            fast_pair / (max_fast + 0.001) fast_share,
            similarity / (max_sim + 0.001) sim_share,
            seed_score / (max_seed + 0.001) seed_share,
            frequency / (max_freq + 0.01) freq_share,
            strength / (max_strength + 0.01) strength_share,
            heat / (max_heat + 0.01) heat_share,
            pair_count / (max_pair + 0.01) pair_share,
            (nn_mass + 0.01) / (nn_users + 0.1) specificity,
            nn_users / sqrt(audience + 2) relative_users,
            nn_leads / (nn_mass + 0.3) neighbor_conversion,
            nn_mass / sqrt(audience + 1) cosine,
            (frequency - favorite) repeat_views,
            (hot + 0.1) / (heat + 0.5) acceleration,
            (saves + 0.5) / (audience + 5) save_rate,
            (leads + 0.1) / (heat + 3) recent_conversion,
            (events + 1) / (audience + 1) repeats_per_user,
            (age_days - anchor_age) gap,
            (pair_count - (frequency > 0)::INT) external_pair_count
        FROM enriched
        """, cache / f"expanded_{part}.parquet")
        print(f"expanded {part + 1}/{PARTS}", flush=True)
    db.close()
