"""Второй этап: фильтр оставляет 100 кандидатов, ансамбль их упорядочивает.

Обе ветки используют один и тот же код и различаются только набором моделей:
  ветка A (базовая): filter + listwise; порядок rb считается по listwise;
  ветка B (графовая): filter + contact + listwise; порядок rg — по
  contact + 0.65 * listwise (считается в finalize).
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np

from common import quote

SHORTLIST = ("request_id", "item_id", "label", "extra", "anchor_age")


def matrix(batch, features):
    """Матрица float32 из столбцов DuckDB; NULL превращается в NaN.

    NaN (а не 0) важен: LightGBM обучен на пропусках и трактует их как
    отдельное направление в дереве, а не как ноль.
    """
    return np.column_stack([
        np.ma.asarray(batch[f], dtype="float32").filled(np.nan) for f in features
    ])


def load(models_dir, with_contact):
    names = ["filter", "listwise"] + (["contact"] if with_contact else [])
    return {n: lgb.Booster(model_file=str(Path(models_dir) / f"{n}.txt")) for n in names}


def keep_top100(batch, first):
    """Выбирает до 100 кандидатов на запрос по скору фильтра.

    np.lexsort сортирует по последнему ключу первым: сначала request_id,
    внутри запроса — по убыванию скора, при равенстве — по item_id.
    """
    order = np.lexsort((batch["item_id"], -first, batch["request_id"]))
    ids = batch["request_id"][order]
    idx = np.arange(len(ids))
    # starts — индекс первого элемента текущего запроса в отсортированном массиве
    starts = np.maximum.accumulate(np.where(np.r_[True, ids[1:] != ids[:-1]], idx, 0))
    return order[idx - starts < 100]


def score(db, cache, pattern, models_dir, out_name, extra_col, with_contact, threads=4):
    """Скорирует все части дня и пишет scored*.parquet (по 100 строк на запрос)."""
    models = load(models_dir, with_contact)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE shortlist(
            request_id VARCHAR, item_id INTEGER, label INTEGER, extra INTEGER,
            anchor_age DOUBLE, stage DOUBLE, contact DOUBLE, listwise DOUBLE)
    """)

    for part in sorted(Path(cache).glob(pattern)):
        batch = db.execute(f"SELECT * FROM {quote(part)}").fetchnumpy()
        if not len(batch["item_id"]):
            continue

        def predict(name):
            # Имена признаков берём из модели, а не из списка в коде:
            # так train и apply не разъедутся.
            return models[name].predict(matrix(batch, models[name].feature_name()), num_threads=threads)

        first = predict("filter")
        keep = keep_top100(batch, first)
        batch = {k: v[keep] for k, v in batch.items()}

        result = {k: batch[k] for k in SHORTLIST}
        result["extra"] = batch[extra_col]          # 0/1: кандидат добавлен графом
        result["stage"] = first[keep]
        result["contact"] = predict("contact") if with_contact else np.zeros(len(keep))
        result["listwise"] = predict("listwise")

        db.register("pred", result)
        db.execute("INSERT INTO shortlist SELECT * FROM pred")
        db.unregister("pred")
        del batch, result
        print("scored", part.name, flush=True)

    db.execute(f"COPY shortlist TO {quote(Path(cache) / out_name)} (FORMAT PARQUET)")
    print(out_name, db.execute(f"SELECT count(*) FROM shortlist").fetchone()[0], flush=True)
