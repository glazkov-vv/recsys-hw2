"""Потоковое чтение архива и воспроизводимое разбиение trainRatings."""
import csv
import gzip
import json
from collections import Counter
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/zen_dataset")
SEED = 42


def ratings(raw):
    # В CSV ключи — строки из цифр и знака минус в одинарных кавычках.
    return json.loads(raw.replace("'", '"'))


def sample():
    """Одновременно считаем статистику полного train и сохраняем выбранные строки."""
    cache = Path("data/sample.json")
    if cache.exists():
        return json.loads(cache.read_text())
    csv.field_size_limit(2**26)
    totals, selected = Counter(), Counter()
    items, subitems = set(), set()
    n = m = 0
    with (gzip.open(ROOT / "user_ratings.gz", "rt") as source,
          gzip.open("data/train.gz", "wt", compresslevel=1) as train,
          gzip.open("data/test.gz", "wt", compresslevel=1) as test):
        reader = csv.DictReader(source)
        for row in reader:
            uid = row["userId"]
            d = ratings(row["trainRatings"])
            totals.update(d.values())
            items.update(d)
            n += 1
            key = blake2b(f"{SEED}/{uid}".encode(), digest_size=8).digest()
            if int.from_bytes(key, "big") % 5:
                continue
            m += 1
            subitems.update(d)
            selected.update(d.values())
            train.write(uid + "\t" + row["trainRatings"] + "\n")
            test.write(uid + "\t" + row["testRatings"] + "\n")
    stats = [[n, len(items), sum(totals.values()), totals[0], totals[1]],
             [m, len(subitems), sum(selected.values()), selected[0], selected[1]]]
    assert set(totals) == {0, 1}
    cache.write_text(json.dumps(stats))
    return stats


def split_train():
    """Коды 0, 1, 2 соответствуют H, A, V. Никакого отбора по значению оценки."""
    cache = Path("data/split.npz")
    if not cache.exists():
        n = sample()[1][2]
        users, offsets = [], [0]
        ids = np.empty(n, np.int64)
        y = np.empty(n, np.int8)
        fold = np.empty(n, np.int8)
        with gzip.open("data/train.gz", "rt") as f:
            for line in f:
                uid, raw = line.split("\t")
                users.append(int(uid))
                d = ratings(raw)
                a, b = offsets[-1], offsets[-1] + len(d)
                offsets.append(b)
                ids[a:b], y[a:b] = list(d), list(d.values())
                rng = np.random.default_rng([SEED, int(uid) % (2**64)])
                order = rng.permutation(len(d)) + a
                fold[order] = np.arange(len(d)) * 10 // len(d)
        fold = (fold >= 6).astype("i1") + (fold >= 8).astype("i1")
        keys, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
        np.savez(cache, users=users, offsets=offsets, keys=keys, counts=counts,
                 item=index.astype("i4"), y=y, fold=fold)
    with np.load(cache) as data:
        return dict(data)


def metadata(catalog):
    keep = set(catalog)
    csv.field_size_limit(2**26)
    rows = {}
    with gzip.open(ROOT / "item_meta.gz", "rt") as f:
        for row in csv.DictReader(f):
            key = int(row["itemId"])
            if key in keep:
                rows[key] = row["title"], row["content"][:2500]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["title", "body"]).reindex(catalog).fillna("")


def matrices(data, size=10_000):
    """Каталог только по H. В sparse хранится +1 за лайк, -1 за ноль, 0 за пропуск."""
    from scipy.sparse import csr_matrix

    idx, fold = data["item"], data["fold"]
    freq = np.bincount(idx[fold == 0], minlength=len(data["keys"]))
    top = np.argsort(-freq, kind="stable")[:size]
    assert freq[top[-1]] > 0
    code = np.full(len(freq), -1, np.int32)
    code[top] = np.arange(size)
    cols = code[idx]
    rows = np.repeat(np.arange(len(data["users"]), dtype="i4"), np.diff(data["offsets"]))
    parts = []
    for part in range(3):
        mask = (cols >= 0) & (fold == part)
        parts.append(csr_matrix((2 * data["y"][mask] - 1, (rows[mask], cols[mask])),
                                shape=(len(data["users"]), size)))
    return data["keys"][top], parts
