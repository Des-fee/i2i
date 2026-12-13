"""Персонализированные блуждания по графу «покупатель–объявление».

Для каждой пары «микрокатегория × регион» строится разреженная матрица
покупатель×объявление. От профиля запроса (свежие просмотры + опора +
история) находим похожих покупателей и распространяем интерес на 2 и 4 шага.
"""
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from common import DAY


def normalize(x, axis=1, power=1):
    """Делит строку (или столбец) на её сумму в степени power.

    power < 1 — мягкая нормировка: популярный узел не получает ровно тот же
    вес, что редкий, но и не обнуляется полностью.
    """
    sums = np.asarray(x.sum(axis=axis)).ravel()
    mult = 1 / np.maximum(sums, 0.001) ** power
    return x.multiply(mult[:, None] if axis == 1 else mult).tocsr()


def top(matrix, k, exclude=None):
    """Оставляет k самых больших значений в каждой строке.

    Это ключ к памяти: полное произведение матриц было бы плотным.
    exclude — колонка, которую нельзя оставлять (свой же покупатель).
    """
    rows = []
    for i in range(matrix.shape[0]):
        a, b = matrix.indptr[i:i + 2]
        val = matrix.data[a:b]
        col = matrix.indices[a:b]
        if exclude is not None:
            val[col == exclude[i]] = 0
        if len(val) > k:
            keep = np.argpartition(val, -k)[-k:]
            rows.append(keep + a)
        else:
            rows.append(np.arange(a, b))
    ix = np.concatenate(rows)
    out = csr_matrix(
        (matrix.data[ix], matrix.indices[ix], np.cumsum([0] + [len(r) for r in rows])),
        shape=matrix.shape,
    )
    out.eliminate_zeros()
    return out


def gather(m, row, col):
    """Достаёт m[row, col] для пар, попавших в итоговый топ.

    Построчный доступ к CSR быстрый, поэлементный — нет; поэтому строка
    раскладывается во временный плотный буфер (он же чистится после использования).
    """
    values = np.empty(len(col), dtype=np.float32)
    starts = np.searchsorted(row, np.arange(m.shape[0] + 1))
    scratch = np.zeros(m.shape[1], dtype=np.float32)
    for n, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        left, right = m.indptr[n:n + 2]
        indices = m.indices[left:right]
        scratch[indices] = m.data[left:right]
        values[a:b] = scratch[col[a:b]]
        scratch[indices] = 0
    return values


def walk(h, qs, cut):
    """Один батч запросов внутри одной группы.

    h — события группы (user_id, item_id, t, kind), t < cut.
    qs — список (request_id, user_id, anchor_item_id).
    """
    mask = h["t"] < cut
    if not mask.any():
        return
    users, u = np.unique(h["user_id"][mask], return_inverse=True)
    items, i = np.unique(h["item_id"][mask], return_inverse=True)
    t = (h["t"][mask] - cut) / DAY       # отрицательное время в сутках
    k = h["kind"][mask]
    shape = (len(users), len(items))

    def sparse(w):
        return csr_matrix((w.astype("float32"), (u, i)), shape=shape)

    # X — основной граф: затухание 12 суток, sqrt(kind) как мягкий бонус,
    # log1p сжимает гиперактивных. C — только сообщения (8 суток).
    # R — свежая активность (1.5 суток).
    x = sparse(np.exp(t / 12) * np.sqrt(k))
    x.data = np.log1p(x.data)
    contact = sparse((k == 3) * np.exp(t / 8))
    contact.eliminate_zeros()
    recent = sparse(np.exp(t / 1.5) * np.sqrt(k))
    recent.data = np.log1p(recent.data)

    pop = np.asarray(x.sum(axis=0)).ravel()
    activity = np.asarray(x.sum(axis=1)).ravel()
    fwd = normalize(x)                          # покупатель -> объявления
    rev = normalize(x.T.tocsr(), power=0.76)    # объявление -> покупатели
    targeted = normalize(contact, power=0.6)    # покупатель -> куда писал
    recent_norm = normalize(recent, power=0.8)

    us = np.searchsorted(users, [r[1] for r in qs])
    anchors = np.searchsorted(items, [r[2] for r in qs])
    valid = (
        (users[us.clip(max=len(users) - 1)] == [r[1] for r in qs])
        & (items[anchors.clip(max=len(items) - 1)] == [r[2] for r in qs])
    )

    # Батчи по 32 запроса: матрицы профиля получаются маленькими и плотными.
    for start in range(0, len(qs), 32):
        ids = np.flatnonzero(valid[start:start + 32]) + start
        if not len(ids):
            continue
        qu = us[ids]
        anchor = csr_matrix(
            (np.ones(len(ids), dtype="float32"), (np.arange(len(ids)), anchors[ids])),
            shape=(len(ids), len(items)),
        )
        # Профиль: 20 свежих объявлений + опора (0.55) + 45 из истории (0.35).
        profile = normalize(top(recent[qu], 20)) + 0.55 * anchor + 0.35 * normalize(top(x[qu], 45))
        # Похожие покупатели; штраф за активность, обрезка до 350, обострение.
        nbr = top((profile @ rev).multiply(1 / np.sqrt(2 + activity)).tocsr(), 350, qu)
        nbr.data **= 1.65
        nbr = normalize(nbr)

        p2 = nbr @ fwd
        p2b = p2.multiply((1 + pop) ** (-0.4)).tocsr()   # штраф за популярность
        lead = nbr @ targeted
        fresh = nbr @ recent_norm
        # 4 шага: топ-65 объявлений -> их покупатели -> снова объявления.
        p4 = top(normalize(top(p2b, 65)) @ rev, 250, qu)
        p4 = normalize(p4) @ fwd
        # Прямые co-viewers опоры.
        direct = normalize(top(anchor @ rev, 220, qu)) @ fwd
        combo = (normalize(p2b) + normalize(p4)
                 + normalize(lead) * 0.45 + normalize(fresh) * 0.6
                 + normalize(direct) * 0.45)
        best = top(combo, 350).tocoo()
        if not len(best.data):
            continue
        result = {
            "request_id": np.array([qs[j][0] for j in ids], dtype=object)[best.row],
            "item_id": items[best.col],
            "walk_score": best.data,
            "walk_pop": pop[best.col],
        }
        for name, m in [
            ("two_step", p2), ("penalized", p2b), ("four_step", p4),
            ("to_contact", lead), ("fresh_walk", fresh), ("direct_walk", direct),
        ]:
            result[name] = gather(m, best.row, best.col)
        yield result


def run(root, day):
    """Считает walk.parquet для одного дня: test4 (day=0) или d{day}."""
    root = Path(root)
    db = duckdb.connect()
    db.execute("set threads=3; set memory_limit='2GB'; set preserve_insertion_order=true")
    db.execute("set temp_directory='" + str(root / 'walk_spill').replace("'", "''") + "'")
    folder = root / ("test4" if day == 0 else f"d{day}")
    db.execute("""
        CREATE TEMP TABLE results(request_id VARCHAR, item_id INTEGER,
            walk_score FLOAT, walk_pop FLOAT, two_step FLOAT, penalized FLOAT,
            four_step FLOAT, to_contact FLOAT, fresh_walk FLOAT, direct_walk FLOAT)
    """)

    requests = defaultdict(list)
    for cat, reg, rid, user, item in db.execute(
        f"SELECT microcat_id, region_id, request_id, user_id, anchor_item_id "
        f"FROM '{folder}/q.parquet' ORDER BY request_id"
    ).fetchall():
        requests[cat, reg].append((rid, user, item))

    src = root / "sorted7.parquet"
    groups = db.execute(f"SELECT microcat_id, count(*) FROM '{src}' GROUP BY 1 ORDER BY 1").fetchall()
    batches, n = [], 0
    for cat, size in groups:
        # Режем по микрокатегориям, чтобы батч был не больше ~3.5 млн строк.
        if n == 0 or n + size > 3_500_000:
            batches.append([cat, cat])
            n = 0
        batches[-1][1] = cat
        n += size

    pending = []

    def flush():
        if not pending:
            return
        data = {k: np.concatenate([r[k] for r in pending]) for k in pending[0]}
        db.register("buf", data)
        db.execute("INSERT INTO results SELECT * FROM buf")
        db.unregister("buf")
        pending.clear()

    start = time.monotonic()
    for b, (lo, hi) in enumerate(batches):
        raw = db.execute(
            f"SELECT * FROM '{src}' WHERE microcat_id BETWEEN {lo} AND {hi}"
        ).fetchnumpy()
        cat, reg = raw.pop("microcat_id"), raw.pop("region_id")
        bounds = np.r_[0, np.flatnonzero((cat[1:] != cat[:-1]) | (reg[1:] != reg[:-1])) + 1, len(cat)]
        for a, z in zip(bounds[:-1], bounds[1:]):
            key = (cat[a], reg[a])
            if key not in requests:
                continue
            h = {k: v[a:z] for k, v in raw.items()}
            pending.extend(walk(h, requests[key], -day * DAY))
            if len(pending) >= 65:
                flush()
        print(b + 1, len(batches), round(time.monotonic() - start, 1), flush=True)

    flush()
    db.execute(f"COPY results TO '{folder}/walk.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    print("walk rows", db.execute("SELECT count(*) FROM results").fetchone()[0], flush=True)
