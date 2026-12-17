"""Check event-only paging against a reference that visits every sample."""
import math
import random
import unittest

from fcontracts.paging import page_times_one


def dense_pages(binary, p0, p1, threshold, kind):
    statistic = 0.0
    pages = []
    for i, event in enumerate(binary):
        ratio = p1 / p0 if event else (1 - p1) / (1 - p0)
        if kind == 'sr':
            statistic = (1.0 + statistic) * ratio
            limit = threshold
        else:
            statistic = max(0.0, statistic + math.log(ratio))
            limit = math.log(threshold)
        if statistic >= limit:
            pages.append(i)
            statistic = 0.0
    return pages


class SparsePagingEquivalence(unittest.TestCase):
    def test_sparse_matches_dense_through_gaps_and_resets(self):
        rng = random.Random(382)
        for p0, p1 in ((0.001, 0.01), (0.1, 0.35), (0.4, 0.65)):
            for kind in ('sr', 'cusum'):
                for trial in range(30):
                    with self.subTest(p0=p0, p1=p1, kind=kind, trial=trial):
                        binary = ([0] * rng.randrange(1, 60)
                                  + [1] * rng.randrange(5, 30)
                                  + [rng.randrange(2, 25) == 2 for _ in range(200)]
                                  + [1] * rng.randrange(20, 40))
                        events = [i for i, value in enumerate(binary) if value]
                        expected = dense_pages(binary, p0, p1, 2471.5, kind)
                        self.assertGreaterEqual(len(expected), 1)
                        self.assertEqual(page_times_one(events, p0, p1, 2471.5, kind), expected)
