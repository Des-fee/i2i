"""Слияние базового пула и графа, плюс до 75 новых кандидатов.

merge не заменяет пул, а дополняет его: добавляет объявления из блужданий,
которых там не было, и превращает все графовые скоры в признаки.
"""
from pathlib import Path

from common import PARTS, connect, parquet, quote, view


def build(data, cache):
    data, cache = Path(data), Path(cache)
    db = connect(cache, memory="2GB", threads=3)
    for name in ("walk", "q", "messages", "labels", "demand"):
        view(db, name, cache / f"{name}.parquet")
    view(db, "catalog", data / "catalog.parquet")

    # Допустимые графовые кандидаты: та же группа, не опора, без контакта.
    db.execute("""
        CREATE TEMP TABLE eligible AS
        SELECT w.*, (c.location_id = q.location_id)::INT AS loc_match,
               row_number() OVER (
                   PARTITION BY w.request_id ORDER BY w.walk_score DESC, w.item_id
               ) AS walk_rank
        FROM walk w JOIN q USING (request_id)
        JOIN catalog c ON c.item_id = w.item_id
            AND c.microcat_id = q.microcat_id AND c.region_id = q.region_id
        ANTI JOIN messages m ON m.user_id = q.user_id AND m.item_id = w.item_id
        WHERE w.item_id <> q.anchor_item_id
    """)
    db.execute("CREATE TEMP TABLE short_stats AS SELECT * FROM demand SEMI JOIN eligible USING (item_id)")

    for j in range(PARTS):
        db.execute(f"CREATE OR REPLACE TEMP VIEW base AS SELECT * FROM read_parquet({quote(cache / f'expanded_{j}.parquet')})")
        parquet(db, f"""
        WITH w AS (SELECT * FROM eligible WHERE hash(request_id) % {PARTS} = {j}),
        novel AS (
            SELECT w.request_id, w.item_id, w.loc_match same_location, 0 frequency,
                   0 favorite, 0 strength, 99 recency_rank, 99 age_days, 0 cold_start,
                   1 extra, 1 from_walk, (l.item_id IS NOT NULL)::INT AS label
            FROM w ANTI JOIN base USING (request_id, item_id)
            LEFT JOIN labels l USING (request_id, item_id)
            QUALIFY row_number() OVER (
                PARTITION BY w.request_id ORDER BY walk_rank
            ) <= 75
        ),
        merged AS (
            SELECT *, 0 from_walk FROM base
            UNION ALL BY NAME SELECT * FROM novel
        ),
        prepared AS (
            SELECT m.* EXCLUDE (anchor_age), max(m.anchor_age) OVER g anchor_age,
                   w.* EXCLUDE (request_id, item_id, loc_match),
                   w.walk_score / (0.00001 + max(w.walk_score) OVER g) walk_relative,
                   w.four_step / (0.000001 + w.two_step) diffusion,
                   w.to_contact / (0.0001 + w.two_step) relative_leads,
                   w.two_step / (0.00001 + max(w.two_step) OVER g) two_relative,
                   w.four_step / (0.00001 + max(w.four_step) OVER g) four_relative,
                   w.fresh_walk / (0.0001 + w.two_step) walk_trend,
                   d.events24, d.contacts24, d.saves24, d.mean_dwell, d.engaged, d.recent_events
            FROM merged m LEFT JOIN w USING (request_id, item_id)
            LEFT JOIN short_stats d ON d.item_id = m.item_id
            WINDOW g AS (PARTITION BY m.request_id)
        )
        SELECT * FROM prepared
        """, cache / f"graph7_{j}.parquet")
        print(f"merged {j + 1}/{PARTS}", flush=True)
    db.close()
