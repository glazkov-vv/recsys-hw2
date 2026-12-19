"""Граф RP3β, текстовый поиск, слабая разметка и модель связи двух статей."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline

from .data import SEED


def tfidf(text):
    return TfidfVectorizer(token_pattern=r"(?u)\b\w{4,}\b", min_df=2, max_df=.08,
                           max_features=60_000, sublinear_tf=True,
                           dtype=np.float32).fit_transform(text)


def product(left, right, start, end):
    return (left[start:end] @ right).toarray()


def best(sim, k):
    # Стабильный порядок при равенстве оценок, пропускаем нули.
    return np.argsort(-sim, axis=1, kind="stable")[:, :k]


def build(history, meta, graph_k=120, text_k=40, block=128):
    likes = (history > 0).astype("f")
    seen = abs(history).astype("f")
    pos, views = likes.sum(axis=0).A1, seen.sum(axis=0).A1
    prior = pos.sum() / views.sum()
    rate = (pos + 30 * prior) / (views + 30)
    # P(i→u) P(u→j) / deg(j)^β. Начало пути user→i фиксировано опорой i.
    it = likes.T.tocsr()
    walk = normalize(it, norm="l1")
    dest = normalize(likes, norm="l1").multiply(np.maximum(pos, 1) ** -.5).tocsr()
    intro = tfidf(meta.title + " " + meta.title + " " + meta.body.str[:300])
    title = tfidf(meta.title)
    # Отдельный фрагмент текста для учителя. Оба сходства скрыты от моделей.
    tail = tfidf(meta.body.str[300:])
    lsa = normalize(TruncatedSVD(64, n_iter=5, random_state=SEED).fit_transform(tail))
    intro_t, title_t, tail_t = (x.T.tocsr() for x in (intro, title, tail))
    frames = []
    for a in range(0, len(meta), block):
        b = min(a + block, len(meta))
        graph = product(walk, dest, a, b)
        text = product(intro, intro_t, a, b)
        row = np.arange(b - a)
        graph[row, row + a] = text[row, row + a] = 0
        mask = np.zeros_like(graph, bool)
        mask[row[:, None], best(graph, graph_k)] = True
        mask &= graph > 0
        nn = best(text, text_k)
        mask[row[:, None], nn] |= text[row[:, None], nn] > 0
        r, j = np.nonzero(mask)
        i = r + a
        co = product(it, likes, a, b)[r, j]
        obs = product(it, seen, a, b)[r, j]
        cond = (co + 15 * rate[j]) / (obs + 15)
        lex = product(tail, tail_t, a, b)[r, j]
        latent = (lsa[i] * lsa[j]).sum(axis=1)
        frames.append(pd.DataFrame(dict(
            src=i.astype("i4"), dst=j.astype("i4"),
            graph=np.log1p(1e4 * graph[r, j]), intro=text[r, j],
            title=product(title, title_t, a, b)[r, j],
            cosine=co / np.sqrt(np.maximum(1, pos[i] * pos[j])),
            common=np.log1p(co), exposed=np.log1p(obs),
            src_rate=rate[i], rate=rate[j], conditional=cond, lift=cond - rate[j],
            popularity=np.log1p(pos[j]), views=np.log1p(views[j]),
            src_views=np.log1p(views[i]), src_likes=np.log1p(pos[i]),
            label=(lex >= .06) & (latent >= .35),
            labeled=(tail.getnnz(axis=1)[i] >= 10) & (tail.getnnz(axis=1)[j] >= 10)
        )))
    return pd.concat(frames, ignore_index=True)


REL_FEATURES = ["graph", "intro", "title", "cosine", "common", "exposed"]


def relevance(pairs, n_items):
    # Удерживаем опорные объекты и исключаем из обучения также обратные пары.
    hold = np.random.default_rng(SEED).permutation(n_items) < n_items // 5
    i, j = pairs.src.to_numpy(), pairs.dst.to_numpy()
    train = ~hold[i] & ~hold[j] & pairs.labeled.to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    model.fit(pairs.loc[train, REL_FEATURES], pairs.label[train])
    pairs["hold"] = hold[i]
    pairs["rel"] = expit(model.decision_function(pairs[REL_FEATURES])).astype("f")
    return model, train.sum()
