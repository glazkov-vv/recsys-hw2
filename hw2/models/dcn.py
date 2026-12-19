"""Обучение Deep & Cross Network на фактически оценённых кандидатах."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from .data import SEED

FEATURES = ["graph", "intro", "title", "cosine", "common", "exposed", "src_rate",
            "rate", "conditional", "lift", "popularity", "views", "src_views",
            "src_likes", "rel"]


def examples(pairs, history, target):
    """Индекс пары, группа (u, i), метка. Неоценённые объекты не участвуют."""
    links = csr_matrix((np.arange(len(pairs), dtype="i4"), (pairs.src, pairs.dst)),
                       shape=(history.shape[1],) * 2)
    u, i = (history > 0).nonzero()
    chunks = []
    for a in range(0, len(u), 4096):
        end = min(a + 4096, len(u))
        group = np.arange(a, end, dtype="i4")
        subset = links[i[a:end]]
        g = np.repeat(group, np.diff(subset.indptr))
        y = np.asarray(target[u[g], subset.indices]).ravel()
        keep = y != 0
        chunks.append((subset.data[keep], g[keep], (y[keep] == 1)))
    return tuple(np.concatenate(part) for part in zip(*chunks))


def group_ndcg(scores, examples, k=10):
    rows, group, y = examples
    # Внутри группы порядок при равенстве задан индексом кандидата.
    order = np.lexsort((rows, -scores[rows], group))
    g = group[order]
    _, first, count = np.unique(g, return_index=True, return_counts=True)
    rank = np.arange(len(g)) - np.repeat(first, count)
    weights = np.r_[1 / np.log2(np.arange(2, k + 2)), 0.]
    dcg = np.add.reduceat(y[order] * weights[rank.clip(max=k)], first)
    n_pos = np.add.reduceat(y[order].astype(int), first)
    idcg = np.r_[0, weights.cumsum()][n_pos.clip(max=k)]
    valid = n_pos > 0
    mixed = valid & (count > n_pos)
    return dict(groups=len(count), positive=valid.sum(), mixed=mixed.sum(),
                ndcg=(dcg[valid] / idcg[valid]).mean(),
                ndcg_mixed=(dcg[mixed] / idcg[mixed]).mean())


class Cross(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * .01)
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, x):
        return x + x0 * (x @ self.weight).unsqueeze(1) + self.bias


class DCN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.cross = nn.ModuleList([Cross(dim) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Dropout(.1),
                                  nn.Linear(64, 32), nn.ReLU())
        self.out = nn.Linear(dim + 32, 1)

    def forward(self, x):
        z = x
        for layer in self.cross:
            z = layer(x, z)
        return self.out(torch.cat([z, self.deep(x)], dim=1)).squeeze(1)


def fit_dcn(pairs, train, valid, epochs=8):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    idx, _, labels = train
    features = pairs[FEATURES].to_numpy(dtype="f")
    scaler = StandardScaler().fit(features[idx])
    x = torch.from_numpy(np.ascontiguousarray(scaler.transform(features))).clamp(-6, 6)
    y = torch.tensor(labels, dtype=torch.float32)
    rows = torch.from_numpy(idx)
    model = DCN(x.size(1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    loss = nn.BCEWithLogitsLoss()
    log, best = [], -np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(rows)).split(2048):
            optimizer.zero_grad()
            loss(model(x[rows[batch]]), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(b) for b in x.split(8192)]).numpy()
        metrics = group_ndcg(logits, valid)
        val = logits[valid[0]]
        ce = (np.logaddexp(0, val) - valid[2] * val).mean()
        log.append((epoch, ce, metrics["ndcg"], metrics["ndcg_mixed"]))
        if metrics["ndcg"] > best:
            best = metrics["ndcg"]
            pairs["dcn"] = expit(logits)
    return pd.DataFrame(log, columns=["epoch", "logloss", "NDCG@10", "NDCG@10 mixed"])
