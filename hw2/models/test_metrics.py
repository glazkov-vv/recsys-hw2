"""Маленькие проверки контракта выдачи, запускаются через python -m unittest."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import evaluation as ev


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.known = csr_matrix(([1, -1, 1], ([0, 0, 1], [0, 2, 1])),
                                shape=(3, 15), dtype="i1")

    def test_denominator_includes_missing_targets(self):
        # Вторая цель пользователя 0 отсутствует в пуле. -1 не должен
        # превратиться в попадание по последней колонке матрицы.
        truth = csr_matrix(([1, 1, 1], ([0, 0, 1], [4, 14, 0])),
                           shape=self.known.shape, dtype="i1")
        pred = np.array([[4, -1], [2, 0], [1, 3]])
        scores = ev.evaluate(pred, truth)
        np.testing.assert_allclose(scores["Recall@2"], [.5, 1])
        w = 1 / np.log2(3)
        np.testing.assert_allclose(scores["NDCG@2"], [1 / (1 + w), w])

    def test_exclusions(self):
        targets = csr_matrix(([1, 1, 1, 1], ([0, 0, 1, 2], [2, 4, 0, 3])),
                             shape=self.known.shape, dtype=bool)
        truth, stats = ev.eligible(self.known, targets, np.array([2, 1, 2]))
        np.testing.assert_array_equal(truth.nonzero(), ([0, 1], [4, 0]))
        self.assertEqual(stats["Исключено целей"].sum(), 3)

    def test_common_pool_and_fallback(self):
        pairs = pd.DataFrame(dict(src=[0, 0, 0], dst=[2, 4, 3],
                                  intro=[.1, .2, .3], graph=[1., 2., 3.],
                                  rel=[.95, .4, .1], dcn=[.9, .1, .4]))
        pool, top = ev.recommend(self.known, pairs, ev.popular(self.known), limit=12)
        np.testing.assert_array_equal(pool[0, :2], [3, 4])
        np.testing.assert_array_equal(top["dcn"][0, :2], [3, 4])
        np.testing.assert_array_equal(top["rel"][0, :2], [4, 3])
        for output in top.values():
            self.assertFalse(self.known.toarray()[np.arange(3)[:, None], output].any())
            self.assertTrue(all(len(set(row)) == 10 for row in output))
