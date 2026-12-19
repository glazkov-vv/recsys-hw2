"""Сбор выдачи без доступа к целям и макрометрики по пользователям."""
import gzip

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .data import ratings


def popular(known):
    order = np.argsort(-(known > 0).sum(axis=0).A1, kind="stable")
    result = np.empty((known.shape[0], 10), dtype="i4")
    for u in range(len(result)):
        seen = known.indices[known.indptr[u]:known.indptr[u+1]]
        # Среди первых |seen|+10 заведомо хватит новых объектов.
        top = order[:len(seen) + 10]
        result[u] = top[~np.isin(top, seen)][:10]
    return result


def recommend(known, pairs, fallback, limit=300, scores=("rel", "dcn")):
    """Общий top-M по сигналу поиска. Затем пересортировка по моделям."""
    n_users, n_items = known.shape
    anchors = (known > 0).astype("f")

    def links(values):
        return csr_matrix((values, (pairs.src, pairs.dst)), shape=(n_items, n_items))

    base = links((pairs.graph + 10 * pairs.intro).to_numpy())
    vote = links(np.ones(len(pairs), dtype="f"))
    models = {name: links(pairs[name].to_numpy()) for name in scores}
    result = {name: np.empty_like(fallback) for name in scores}
    pool = np.full((n_users, limit), -1, dtype="i4")
    for a in range(0, n_users, 128):
        likes = anchors[a:a + 128]
        retrieval = (likes @ base).toarray()
        retrieval[known[a:a + 128].nonzero()] = 0
        # Сортировка по индексу при совпадении оценок, включая границу M.
        for r, values in enumerate(retrieval):
            ids = np.flatnonzero(values)
            if len(ids) > limit:
                ids = ids[np.argsort(-values[ids], kind="stable")[:limit]]
                ids.sort()
            pool[a + r, :len(ids)] = ids
        ids = pool[a:a + 128]
        row = np.arange(len(ids))[:, None]
        norm = np.sqrt(np.maximum(1, (likes @ vote).toarray()[row, ids]))
        for name, matrix in models.items():
            value = (likes @ matrix).toarray()[row, ids] / norm
            value[ids < 0] = -np.inf
            top = ids[row, np.argsort(-value, axis=1, kind="stable")[:, :10]]
            for r in np.flatnonzero(top[:, -1] == -1):
                extra = fallback[a + r]
                fill = extra[~np.isin(extra, top[r])]
                missing = top[r] == -1
                top[r, missing] = fill[:missing.sum()]
            result[name][a:a + len(top)] = top
    return pool, result


def test_targets(users, catalog):
    """Вызывается после фиксации всех предсказаний. Учитываем и недоступные цели."""
    index = {str(item): j for j, item in enumerate(catalog)}
    rows, cols = [], []
    total = np.zeros(len(users), int)
    events = 0
    with gzip.open("data/test.gz", "rt") as source:
        for u, line in enumerate(source):
            uid, raw = line.split("\t")
            assert int(uid) == users[u]
            d = ratings(raw)
            events += len(d)
            for key, rating in d.items():
                if rating == 1:
                    total[u] += 1
                    if key in index:
                        rows.append(u)
                        cols.append(index[key])
    assert u + 1 == len(users)
    targets = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                         shape=(len(users), len(catalog)))
    return targets, total, events


def eligible(known, targets, total):
    """Последовательное применение общих правил. Не требуем попадания в i2i."""
    records = []

    def step(name, counts):
        records.append([name, np.count_nonzero(counts), counts.sum()])

    step("Все пользователи", np.ones(len(total), int))
    records[0][2] = int(total.sum())
    step("Есть хотя бы одна цель", total)
    step("Цели внутри каталога", targets.getnnz(axis=1))
    seen = abs(known).astype(bool)
    fresh = targets.astype("i1") - targets.multiply(seen).astype("i1")
    fresh.eliminate_zeros()
    step("Без известных объектов", fresh.getnnz(axis=1))
    fresh = fresh.multiply((known > 0).getnnz(axis=1)[:, None] > 0).tocsr()
    fresh.eliminate_zeros()
    step("Есть опора в каталоге", fresh.getnnz(axis=1))
    stats = pd.DataFrame(records, columns=["Правило", "Пользователи", "Цели"]).set_index("Правило")
    stats[["Исключено пользователей", "Исключено целей"]] = -stats.diff().fillna(0).astype(int)
    return fresh, stats


def evaluate(pred, truth):
    """Все допустимые цели входят в знаменатель, даже при пустом пуле."""
    n = truth.getnnz(axis=1)
    users = np.flatnonzero(n)
    k = pred.shape[1]
    # При двумерных индексах scipy может вернуть sparse вместо ndarray.
    ids = pred[users]
    values = truth[np.repeat(users, k), ids.ravel()]
    hits = np.asarray(values).reshape(ids.shape) * (ids >= 0)
    weights = 1 / np.log2(np.arange(2, k + 2))
    ideal = weights.cumsum()[np.minimum(k, n[users]) - 1]
    return pd.DataFrame({f"NDCG@{k}": (hits @ weights) / ideal,
                         f"Recall@{k}": hits.sum(axis=1) / n[users]}, index=users)
